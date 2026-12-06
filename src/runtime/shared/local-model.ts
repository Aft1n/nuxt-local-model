import type {
  LocalModelCallOptionsForName,
  LocalModelName,
  LocalModelPipeline,
  LocalModelPipelineOptions,
  LocalModelResolvedModelForName,
  LocalModelRuntimeConfig,
  LocalModelServerLimits,
  LocalModelStreamChunk,
  LocalModelStreamOptions,
  LocalModelTransferMode,
} from "../types"
import {
  applyLocalModelEnvironment,
  canUseServerWorkerForRuntime,
  type InternalLocalModelRuntimeConfig,
  resolveModelDefinition,
  resolveRuntimeConfig,
  type ResolvedLocalModelRuntimeConfig,
} from "../utils"
import { ConcurrencyLimiter, ServerModelPool } from "./server-limiter"
import { createAsyncTokenQueue } from "./async-queue"
import { runPipelineStream } from "./stream-helper"

const modelCache = new Map<string, Promise<LocalModelPipeline>>()
const modelRefs = new Map<Promise<LocalModelPipeline>, number>()
const serverWorkerCache = new Map<string, Promise<LocalModelPipeline>>()
const serverWorkerRefs = new Map<Promise<LocalModelPipeline>, number>()
const limiters = new Map<string, ConcurrencyLimiter>()
const serverPool = new ServerModelPool<LocalModelPipeline>()

const warnedMessages = new Set<string>()
let onnxBackendPromise: Promise<void> | null = null
let nextServerRequestSeq = 0
const runtimeConfigSymbol = Symbol.for("nuxt-local-model:runtime-config")
const SERVER_WORKER_RUN_TIMEOUT_MS = 120_000

type ServerWorkerMessage =
  | {
      id: string
      requestId?: string
      ok?: boolean
      type: "run" | "stream-chunk" | "stream-end" | "dispose"
      result?: unknown
      token?: string
      error?: string
    }

function getRuntimeConfigStore(): InternalLocalModelRuntimeConfig | null {
  return ((globalThis as Record<PropertyKey, unknown>)[runtimeConfigSymbol] as InternalLocalModelRuntimeConfig | null) || null
}

function setRuntimeConfigStore(config: InternalLocalModelRuntimeConfig | null) {
  ;(globalThis as Record<PropertyKey, unknown>)[runtimeConfigSymbol] = config
}

function warnOnce(message: string) {
  if (warnedMessages.has(message)) return
  warnedMessages.add(message)
  console.warn(message)
}

function cacheKey(name: string, task: string, model: string, cacheDir: string) {
  return [name, task, model, cacheDir].join("::")
}

function getLimiter(key: string, limits?: LocalModelServerLimits): ConcurrencyLimiter {
  const existing = limiters.get(key)
  if (existing) return existing
  const created = new ConcurrencyLimiter(limits?.maxConcurrency, limits?.queueTimeoutMs)
  limiters.set(key, created)
  return created
}

export async function resetLocalModelCache(): Promise<void> {
  modelCache.clear()
  modelRefs.clear()
  serverWorkerCache.clear()
  serverWorkerRefs.clear()
  limiters.clear()
  await serverPool.reset()
}

async function createPipelineRunner(task: string, model: string, options: Record<string, unknown>) {
  const { pipeline } = await import("@huggingface/transformers")
  const pipelineFactory = pipeline as unknown as (
    task: string,
    model: string,
    options?: Record<string, unknown>,
  ) => Promise<LocalModelPipeline>
  return pipelineFactory(task, model, options)
}

async function resolveServerWorkerEntry() {
  const [{ existsSync }, pathMod, urlMod] = await Promise.all([
    import("node:fs"),
    import("node:path"),
    import("node:url"),
  ])

  const baseDir = pathMod.dirname(urlMod.fileURLToPath(import.meta.url))
  const jsEntry = pathMod.resolve(baseDir, "../server/worker.js")
  if (existsSync(jsEntry)) return jsEntry

  throw new Error(
    "Server worker entry not found. Run the module build (`nuxt-module-build build`) so `dist/runtime/server/worker.js` exists, or disable `serverWorker`.",
  )
}

async function canUseServerWorkerRuntime(config: ResolvedLocalModelRuntimeConfig) {
  if (typeof window !== "undefined") return false
  if (!canUseServerWorkerForRuntime(config.runtime)) return false

  try {
    const mod = await import("node:worker_threads")
    return typeof mod.Worker === "function"
  } catch {
    return false
  }
}

async function ensurePreferredOnnxBackend(config: ResolvedLocalModelRuntimeConfig) {
  if (typeof window !== "undefined") return
  if (onnxBackendPromise) return onnxBackendPromise

  onnxBackendPromise = (async () => {
    try {
      const onnxruntimeNodeId = "onnxruntime-node"
      const ort = await import(/* @vite-ignore */ onnxruntimeNodeId)
      const backend = (ort.default ?? ort) as typeof ort
      const symbol = Symbol.for("onnxruntime")
      if (!(symbol in globalThis)) {
        ;(globalThis as Record<PropertyKey, unknown>)[symbol] = backend
      }
    } catch {
      warnOnce(
        `[nuxt-local-model] onnxruntime-node is not available in ${config.runtime}; falling back to the default Transformers.js backend.`,
      )
    }
  })()

  return onnxBackendPromise
}

export function isLocalModelRuntimeConfig(value: unknown): value is LocalModelRuntimeConfig {
  return !!value && typeof value === "object" && ("models" in value || "cacheDir" in value || "runtime" in value)
}

export function setLocalModelRuntimeConfig(config: InternalLocalModelRuntimeConfig | null | undefined) {
  if (config) {
    setRuntimeConfigStore(resolveRuntimeConfig(config))
  }
}

function wrapRunnerWithGovernance(
  key: string,
  name: string,
  loaded: LocalModelPipeline,
  callOptions: LocalModelPipelineOptions,
  limits: LocalModelServerLimits | undefined,
  onDispose: () => Promise<void>,
): LocalModelPipeline {
  let disposed = false
  const limiter = getLimiter(key, limits)

  const runWithLimits = async (...args: unknown[]) => {
    serverPool.beginRun(key)
    try {
      return await limiter.run(async () => {
        const input = args[0]
        const runtimeCallOptions = args[1] as Record<string, unknown> | undefined
        return loaded(input, {
          ...(callOptions as Record<string, unknown>),
          ...runtimeCallOptions,
        })
      }, name)
    } finally {
      serverPool.endRun(key, limits)
    }
  }

  const streamWithLimits = (input: unknown, streamOptions: LocalModelStreamOptions = {}) => {
    const mergedOptions: LocalModelStreamOptions = {
      ...(callOptions as Record<string, unknown>),
      ...streamOptions,
    }
    const queue = createAsyncTokenQueue<LocalModelStreamChunk>(mergedOptions.signal)
    if (mergedOptions.signal?.aborted) return queue

    void (async () => {
      serverPool.beginRun(key)
      try {
        await limiter.run(async () => {
          const source = typeof loaded.stream === "function"
            ? loaded.stream(input, mergedOptions)
            : runPipelineStream(loaded, input, mergedOptions)
          for await (const chunk of source) {
            queue.push(chunk)
          }
          queue.close()
        }, name)
      } catch (error) {
        queue.fail(error)
      } finally {
        serverPool.endRun(key, limits)
      }
    })()

    return queue
  }

  return Object.assign(runWithLimits, {
    stream: streamWithLimits,
    dispose: async () => {
      if (disposed) return
      disposed = true
      await onDispose()
    },
  }) as LocalModelPipeline
}

function createServerWorkerRunner(
  name: string,
  task: string,
  model: string,
  options: Record<string, unknown>,
  cacheDir: string,
  runtimeConfig: ResolvedLocalModelRuntimeConfig,
  callOptions: LocalModelPipelineOptions,
): Promise<LocalModelPipeline> {
  const key = cacheKey(name, task, model, cacheDir)
  let pending = serverWorkerCache.get(key)

  if (!pending) {
    const workerPromise = (async () => {
      const workerEntry = runtimeConfig.serverWorkerEntry || await resolveServerWorkerEntry()
      if (runtimeConfig.debug) {
        console.debug(`[nuxt-local-model] using server worker for "${name}" (${task} -> ${model}) at ${workerEntry}`)
      }
      const { Worker } = await import("node:worker_threads")
      const worker = new Worker(workerEntry, {
        workerData: {
          id: key,
          task,
          model,
          options,
          cacheDir,
          allowRemoteModels: runtimeConfig.allowRemoteModels,
          allowLocalModels: runtimeConfig.allowLocalModels,
          debug: runtimeConfig.debug,
        },
      })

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

      const failPendingWork = (reason: string) => {
        const err = new Error(reason)
        for (const [, pendingRun] of pendingRuns) {
          clearTimeout(pendingRun.timeout)
          pendingRun.reject(err)
        }
        pendingRuns.clear()
        for (const [, stream] of pendingStreams) {
          stream.fail(err)
        }
        pendingStreams.clear()
      }

      const handleMessage = (message: ServerWorkerMessage) => {
        if (message.id !== key || !message.requestId) return

        if (message.type === "stream-chunk") {
          const stream = pendingStreams.get(message.requestId)
          if (stream && message.token) {
            stream.push({ token: message.token })
          }
          return
        }

        if (message.type === "stream-end") {
          const stream = pendingStreams.get(message.requestId)
          if (!stream) return
          pendingStreams.delete(message.requestId)
          if (message.ok) {
            stream.push({ token: "", done: true })
            stream.close()
          } else {
            stream.fail(new Error(message.error || "Server worker stream failed"))
          }
          return
        }

        if (message.type !== "run") return
        const pendingRun = pendingRuns.get(message.requestId)
        if (!pendingRun) return

        clearTimeout(pendingRun.timeout)
        pendingRuns.delete(message.requestId)

        if (message.ok) {
          pendingRun.resolve(message.result)
          return
        }

        pendingRun.reject(new Error(message.error || "Server worker model execution failed"))
      }

      worker.on("message", handleMessage)
      worker.once("error", (error) => {
        worker.off("message", handleMessage)
        serverWorkerCache.delete(key)
        serverPool.remove(key)
        failPendingWork(error instanceof Error ? error.message : "Server worker crashed")
      })
      worker.once("exit", (code) => {
        worker.off("message", handleMessage)
        serverWorkerCache.delete(key)
        serverPool.remove(key)
        if (code !== 0) {
          failPendingWork(`Server worker exited with code ${code}`)
        }
      })

      const rawWorkerRunner = Object.assign(
        async (...args: unknown[]) =>
          new Promise((runResolve, runReject) => {
            const requestId = `${key}:${++nextServerRequestSeq}`
            const timeout = setTimeout(() => {
              pendingRuns.delete(requestId)
              runReject(new Error(`Server worker timed out for "${name}"`))
            }, SERVER_WORKER_RUN_TIMEOUT_MS)

            pendingRuns.set(requestId, { resolve: runResolve, reject: runReject, timeout })
            const rawOpts = (args[1] as Record<string, unknown> | undefined) || {}
            const { transfer, ...runOptions } = rawOpts as { transfer?: LocalModelTransferMode } & Record<string, unknown>
            worker.postMessage({
              type: "run",
              requestId,
              args: [args[0], runOptions],
              ...(transfer ? { transfer } : {}),
            })
          }),
        {
          stream: (input: unknown, streamOptions: LocalModelStreamOptions = {}) => {
            const { signal, ...rest } = streamOptions
            const requestId = `${key}:stream:${++nextServerRequestSeq}`
            const queue = createAsyncTokenQueue<LocalModelStreamChunk>(signal)
            if (signal?.aborted) return queue

            pendingStreams.set(requestId, queue)
            if (signal) {
              signal.addEventListener("abort", () => {
                pendingStreams.delete(requestId)
                try {
                  worker.postMessage({ type: "stream-abort", requestId })
                } catch {
                  // Ignore if worker already terminated.
                }
              }, { once: true })
            }
            worker.postMessage({ type: "stream", requestId, args: [input, rest] })
            return queue
          },
          dispose: async () => {
            failPendingWork("Server worker disposed")
            worker.off("message", handleMessage)
            serverWorkerCache.delete(key)
            serverPool.remove(key)
            try {
              worker.postMessage({ type: "dispose" })
            } catch {
              // Ignore if worker is already closed.
            }
            await worker.terminate()
          },
        },
      ) as LocalModelPipeline

      serverPool.register(key, rawWorkerRunner, async () => {
        serverWorkerRefs.delete(pending!)
        await rawWorkerRunner.dispose?.()
      }, runtimeConfig.serverLimits)

      return rawWorkerRunner
    })()

    pending = workerPromise.catch((error) => {
      if (serverWorkerCache.get(key) === pending) {
        serverWorkerCache.delete(key)
      }
      serverWorkerRefs.delete(pending!)
      serverPool.remove(key)
      throw error
    })

    serverWorkerCache.set(key, pending)
    serverWorkerRefs.set(pending, 1)
  } else {
    serverWorkerRefs.set(pending, (serverWorkerRefs.get(pending) ?? 0) + 1)
    serverPool.touch(key, runtimeConfig.serverLimits)
  }

  const handle = pending
  return handle.then(loaded =>
    wrapRunnerWithGovernance(key, name, loaded, callOptions, runtimeConfig.serverLimits, async () => {
      const holders = serverWorkerRefs.get(handle)
      if (holders === undefined) return
      if (holders > 1) {
        serverWorkerRefs.set(handle, holders - 1)
        return
      }
      serverWorkerRefs.delete(handle)
      if (serverWorkerCache.get(key) === handle) {
        serverWorkerCache.delete(key)
      }
      serverPool.remove(key)
      await loaded.dispose?.()
    }),
  )
}

export async function loadLocalModel(
  name: string,
  runtimeConfig: LocalModelRuntimeConfig,
  callOptions: LocalModelPipelineOptions = {},
): Promise<LocalModelPipeline> {
  const resolvedConfig = resolveRuntimeConfig(runtimeConfig)
  const definition = resolveModelDefinition(name, resolvedConfig)
  const engine = definition.engine ?? "transformers"
  const cacheDir = resolvedConfig.cacheDir

  if (engine === "litert") {
    throw new Error(
      `Model "${name}" uses engine "litert", which is browser-only. Call \`useLocalModel("${name}")\` on the client instead.`,
    )
  }

  if (engine === "browser-ai") {
    if (definition.fallback) {
      return loadLocalModel(definition.fallback, runtimeConfig, callOptions)
    }
    throw new Error(
      `Model "${name}" uses engine "browser-ai", which only runs in Chrome browsers. Configure \`fallback: "<alias>"\` to run on the server.`,
    )
  }

  if (engine === "gguf") {
    const key = cacheKey(name, "gguf", definition.source || definition.model, cacheDir)
    let pending = modelCache.get(key)

    if (!pending) {
      pending = (async () => {
        const { createGgufRunner } = await import("../engines/gguf")
        const loaded = await createGgufRunner({
          name,
          source: definition.source || definition.model,
          cacheDir,
          wasmPath: definition.wasmPath,
          engineOptions: definition.engineOptions,
        })
        serverPool.register(key, loaded, async () => {
          modelRefs.delete(pending!)
          if (modelCache.get(key) === pending) modelCache.delete(key)
          await loaded.dispose?.()
        }, resolvedConfig.serverLimits)
        return loaded
      })().catch((error) => {
        if (modelCache.get(key) === pending) modelCache.delete(key)
        modelRefs.delete(pending!)
        serverPool.remove(key)
        throw error
      })
      modelCache.set(key, pending)
      modelRefs.set(pending, 1)
    } else {
      modelRefs.set(pending, (modelRefs.get(pending) ?? 0) + 1)
      serverPool.touch(key, resolvedConfig.serverLimits)
    }

    const handle = pending
    const loaded = await handle
    return wrapRunnerWithGovernance(key, name, loaded, callOptions, resolvedConfig.serverLimits, async () => {
      const holders = modelRefs.get(handle)
      if (holders === undefined) return
      if (holders > 1) {
        modelRefs.set(handle, holders - 1)
        return
      }
      modelRefs.delete(handle)
      if (modelCache.get(key) === handle) modelCache.delete(key)
      serverPool.remove(key)
      await loaded.dispose?.()
    })
  }

  await ensurePreferredOnnxBackend(resolvedConfig)

  if (typeof window === "undefined" && resolvedConfig.serverWorker) {
    if (!(await canUseServerWorkerRuntime(resolvedConfig))) {
      warnOnce(
        `[nuxt-local-model] serverWorker is enabled for ${resolvedConfig.runtime}, but worker threads are not available. Falling back to the main server thread.`,
      )
    } else {
      return createServerWorkerRunner(
        name,
        definition.task,
        definition.model,
        definition.options || {},
        cacheDir,
        resolvedConfig,
        callOptions,
      )
    }
  }

  await applyLocalModelEnvironment({
    cacheDir,
    allowRemoteModels: resolvedConfig.allowRemoteModels,
    allowLocalModels: typeof window === "undefined" ? resolvedConfig.allowLocalModels : false,
  })

  const key = cacheKey(name, definition.task, definition.model, cacheDir)
  let pending = modelCache.get(key)

  if (!pending) {
    pending = createPipelineRunner(definition.task, definition.model, definition.options || {}).then((loaded) => {
      if (typeof window === "undefined") {
        serverPool.register(key, loaded, async () => {
          modelRefs.delete(pending!)
          if (modelCache.get(key) === pending) modelCache.delete(key)
          await loaded.dispose?.()
        }, resolvedConfig.serverLimits)
      }
      return loaded
    }).catch((error) => {
      if (modelCache.get(key) === pending) {
        modelCache.delete(key)
      }
      modelRefs.delete(pending!)
      serverPool.remove(key)
      throw error
    })
    modelCache.set(key, pending)
    modelRefs.set(pending, 1)
  } else {
    modelRefs.set(pending, (modelRefs.get(pending) ?? 0) + 1)
    if (typeof window === "undefined") {
      serverPool.touch(key, resolvedConfig.serverLimits)
    }
  }

  const handle = pending
  const loaded = await handle

  return wrapRunnerWithGovernance(key, name, loaded, callOptions, resolvedConfig.serverLimits, async () => {
    const holders = modelRefs.get(handle)
    if (holders === undefined) return
    if (holders > 1) {
      modelRefs.set(handle, holders - 1)
      return
    }
    modelRefs.delete(handle)
    if (modelCache.get(key) === handle) {
      modelCache.delete(key)
    }
    serverPool.remove(key)
    await loaded.dispose?.()
  })
}

export async function getLocalModel<TName extends LocalModelName>(
  name: TName,
  callOptions: LocalModelCallOptionsForName<TName> = {} as LocalModelCallOptionsForName<TName>,
) {
  const runtimeConfig = getRuntimeConfigStore() || resolveRuntimeConfig(undefined)
  return loadLocalModel(name, runtimeConfig, callOptions) as Promise<LocalModelResolvedModelForName<TName>>
}
