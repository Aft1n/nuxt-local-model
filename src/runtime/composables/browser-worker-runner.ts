import type { LocalModelRunner, LocalModelStreamChunk, LocalModelStreamOptions, LocalModelTransferMode } from "../types"
import type { ResolvedLocalModelRuntimeConfig } from "../utils"
import {
  createTransformersProgressHandler,
  negotiateBrowserExecution,
  type TransformersProgressEvent,
  updateModelStatus,
} from "../shared/model-status"
import { createAsyncTokenQueue } from "../shared/stream-helper"

const workerCache = new Map<string, Promise<LocalModelRunner>>()
const BROWSER_WORKER_INIT_TIMEOUT_MS = 45_000
const BROWSER_WORKER_RUN_TIMEOUT_MS = 120_000
// Use the concrete built worker filename so consuming apps emit the worker asset
// correctly when this module is imported from its published dist output.
const BROWSER_WORKER_ENTRY = "../worker/model.worker.js"
let nextRequestSeq = 0

function formatWorkerError(error: unknown) {
  if (error instanceof Error) return error.message

  if (typeof ErrorEvent !== "undefined" && error instanceof ErrorEvent) {
    const parts = [error.message, error.filename, error.lineno ? `:${error.lineno}` : "", error.colno ? `:${error.colno}` : ""]
      .filter(Boolean)
      .join("")
    return parts || "Browser worker error event"
  }

  if (typeof error === "object" && error) {
    const candidate = error as { message?: unknown; filename?: unknown; lineno?: unknown; colno?: unknown; type?: unknown }
    const parts = [
      typeof candidate.message === "string" ? candidate.message : "",
      typeof candidate.filename === "string" ? candidate.filename : "",
      typeof candidate.lineno === "number" ? `:${candidate.lineno}` : "",
      typeof candidate.colno === "number" ? `:${candidate.colno}` : "",
      typeof candidate.type === "string" ? ` (${candidate.type})` : "",
    ].filter(Boolean)
    if (parts.length) return parts.join("")
  }

  return String(error)
}

export function getOrCreateBrowserWorkerRunner(
  id: string,
  name: string,
  task: string,
  model: string,
  options: Record<string, unknown>,
  cacheDir: string,
  runtimeConfig: ResolvedLocalModelRuntimeConfig,
): Promise<LocalModelRunner> {
  const existing = workerCache.get(id)
  if (existing) return existing

  const created = createBrowserWorkerRunner(id, name, task, model, options, cacheDir, runtimeConfig).catch((error) => {
    workerCache.delete(id)
    updateModelStatus(name, {
      status: "error",
      error: error instanceof Error ? error : new Error(String(error)),
    })
    throw error
  })
  workerCache.set(id, created)
  return created
}

function createBrowserWorkerRunner(
  id: string,
  name: string,
  task: string,
  model: string,
  options: Record<string, unknown>,
  cacheDir: string,
  runtimeConfig: ResolvedLocalModelRuntimeConfig,
): Promise<LocalModelRunner> {
  return (async () => {
    updateModelStatus(name, {
      status: "probing",
      progress: 0,
      error: undefined,
    })

    const negotiated = await negotiateBrowserExecution(options)
    updateModelStatus(name, {
      status: "downloading",
      device: negotiated.device,
      dtype: negotiated.dtype,
    })

    const progressHandler = createTransformersProgressHandler(name)

    return await new Promise<LocalModelRunner>((resolve, reject) => {
      const worker = new Worker(new URL(BROWSER_WORKER_ENTRY, import.meta.url), { type: "module" })
      const pendingRuns = new Map<
        string,
        {
          resolve: (value: unknown) => void
          reject: (reason?: unknown) => void
          timeout: ReturnType<typeof setTimeout>
        }
      >()
      const pendingStreams = new Map<
        string,
        {
          push: (chunk: LocalModelStreamChunk) => void
          close: () => void
          fail: (err: unknown) => void
        }
      >()
      let settled = false
      const debug = runtimeConfig.debug ?? false

      const failPendingWork = (reason: string) => {
        const err = new Error(reason)
        for (const [, pending] of pendingRuns) {
          clearTimeout(pending.timeout)
          pending.reject(err)
        }
        pendingRuns.clear()
        for (const [, stream] of pendingStreams) {
          stream.fail(err)
        }
        pendingStreams.clear()
      }

      const cleanupListeners = () => {
        worker.removeEventListener("message", handleInit)
        worker.removeEventListener("message", handleRun)
        worker.removeEventListener("message", handleProgress)
        if (handleDebug) worker.removeEventListener("message", handleDebug)
        worker.removeEventListener("messageerror", handleMessageError)
        worker.onerror = null
      }

      const terminateWorker = (reason?: string) => {
        clearTimeout(initTimeout)
        if (reason) failPendingWork(reason)
        cleanupListeners()
        workerCache.delete(id)
        worker.terminate()
      }

      const initTimeout = setTimeout(() => {
        if (settled) return
        settled = true
        terminateWorker()
        reject(new Error(`Browser worker model initialization timed out after ${BROWSER_WORKER_INIT_TIMEOUT_MS}ms`))
      }, BROWSER_WORKER_INIT_TIMEOUT_MS)

      const runner: LocalModelRunner = Object.assign(
        async (...args: unknown[]) =>
          new Promise((runResolve, runReject) => {
            const requestId = `${id}:${++nextRequestSeq}`
            const timeout = setTimeout(() => {
              pendingRuns.delete(requestId)
              runReject(new Error(`Browser worker execution timed out after ${BROWSER_WORKER_RUN_TIMEOUT_MS}ms`))
            }, BROWSER_WORKER_RUN_TIMEOUT_MS)
            pendingRuns.set(requestId, { resolve: runResolve, reject: runReject, timeout })
            const rawOptions = (args[1] as Record<string, unknown> | undefined) || {}
            const { transfer, ...runOptions } = rawOptions as { transfer?: LocalModelTransferMode } & Record<string, unknown>
            worker.postMessage({
              type: "run",
              id,
              requestId,
              args: [args[0], runOptions],
              ...(transfer ? { transfer } : {}),
            })
          }),
        {
          stream: (input: unknown, streamOptions: LocalModelStreamOptions = {}) => {
            const { signal, ...callOptions } = streamOptions
            const requestId = `${id}:stream:${++nextRequestSeq}`
            const queue = createAsyncTokenQueue<LocalModelStreamChunk>(signal)
            if (signal?.aborted) return queue

            pendingStreams.set(requestId, queue)
            if (signal) {
              signal.addEventListener("abort", () => {
                pendingStreams.delete(requestId)
                try {
                  worker.postMessage({ type: "stream-abort", id, requestId })
                } catch {
                  // Ignore if worker already terminated.
                }
              }, { once: true })
            }
            worker.postMessage({
              type: "stream",
              id,
              requestId,
              args: [input, callOptions],
            })
            return queue
          },
          dispose: () => {
            try {
              worker.postMessage({ type: "dispose", id })
            } catch {
              // Worker may already be closed.
            }
            terminateWorker("Browser worker disposed")
          },
        },
      )

      const handleInit = (event: MessageEvent<{ id: string; ok: boolean; error?: string; type: string }>) => {
        if (event.data.id !== id || event.data.type !== "init") return
        worker.removeEventListener("message", handleInit)
        if (!event.data.ok) {
          settled = true
          terminateWorker()
          reject(new Error(event.data.error || "Worker model initialization failed"))
          return
        }

        clearTimeout(initTimeout)
        settled = true
        updateModelStatus(name, {
          status: "ready",
          progress: 100,
          device: negotiated.device,
          dtype: negotiated.dtype,
          error: undefined,
        })
        resolve(runner)
      }

      const handleProgress = (event: MessageEvent<{ id?: string; type?: string; event?: TransformersProgressEvent }>) => {
        if (event.data?.id !== id || event.data?.type !== "progress" || !event.data.event) return
        progressHandler(event.data.event)
      }

      const handleDebug = debug
        ? (event: MessageEvent<{ id?: string; type?: string; message?: string; meta?: unknown }>) => {
            if (event.data?.id !== id || event.data?.type !== "debug") return
            console.debug(`[nuxt-local-model] [browser-worker:${id}] ${event.data.message || "debug"}`, event.data.meta ?? "")
          }
        : null

      const handleMessageError = (event: MessageEvent<unknown>) => {
        if (debug) {
          console.error(`[nuxt-local-model] [browser-worker:${id}] messageerror`, event)
        }
        failPendingWork("Browser worker message deserialization failed")
      }

      const handleRun = (event: MessageEvent<{
        id: string
        requestId?: string
        ok?: boolean
        result?: unknown
        token?: string
        error?: string
        type: string
      }>) => {
        if (event.data.id !== id || !event.data.requestId) return

        if (event.data.type === "stream-chunk") {
          const stream = pendingStreams.get(event.data.requestId)
          if (stream && event.data.token) {
            stream.push({ token: event.data.token })
          }
          return
        }

        if (event.data.type === "stream-end") {
          const stream = pendingStreams.get(event.data.requestId)
          if (!stream) return
          pendingStreams.delete(event.data.requestId)
          if (event.data.ok) {
            stream.push({ token: "", done: true })
            stream.close()
          } else {
            stream.fail(new Error(event.data.error || "Worker stream failed"))
          }
          return
        }

        if (event.data.type !== "run") return
        const pending = pendingRuns.get(event.data.requestId)
        if (!pending) return
        clearTimeout(pending.timeout)
        pendingRuns.delete(event.data.requestId)
        if (event.data.ok) pending.resolve(event.data.result)
        else pending.reject(new Error(event.data.error || "Worker model execution failed"))
      }

      worker.addEventListener("message", handleInit)
      worker.addEventListener("message", handleProgress)
      if (handleDebug) worker.addEventListener("message", handleDebug)
      worker.addEventListener("messageerror", handleMessageError)
      worker.addEventListener("message", handleRun)
      worker.onerror = (error) => {
        if (debug) {
          console.error(`[nuxt-local-model] [browser-worker:${id}] error`, error)
        }
        terminateWorker("Browser worker crashed")
        if (!settled) {
          settled = true
          reject(new Error(formatWorkerError(error)))
        }
      }

      worker.postMessage({
        type: "init",
        id,
        task,
        model,
        options: negotiated.options,
        cacheDir,
        allowRemoteModels: runtimeConfig.allowRemoteModels,
        allowLocalModels: false,
        debug,
      })
    })
  })()
}
