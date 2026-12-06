import type { LocalModelRunner, LocalModelStreamChunk, LocalModelStreamOptions } from "../types"
import { getModelStatus, subscribeModelStatus, updateModelStatus } from "../shared/model-status"
import { createAsyncTokenQueue } from "../shared/async-queue"

const DEFAULT_PROBE_TIMEOUT_MS = 4000
const DEFAULT_CREATE_TIMEOUT_MS = 15_000

export interface BrowserAiEngineOptions {
  name?: string
  fallback?: string
  engineOptions?: Record<string, unknown>
  loadFallback?: (alias: string) => Promise<LocalModelRunner>
  probeTimeoutMs?: number
  createTimeoutMs?: number
  signal?: AbortSignal
}

export interface BrowserAiAvailabilityOptions {
  timeoutMs?: number
  engineOptions?: Record<string, unknown>
}

interface LanguageModelSessionLike {
  prompt(input: string, options?: { signal?: AbortSignal } & Record<string, unknown>): Promise<string>
  promptStreaming?(
    input: string,
    options?: { signal?: AbortSignal } & Record<string, unknown>,
  ): AsyncIterable<string> | ReadableStream<string>
  destroy?(): void | Promise<void>
}

interface LanguageModelFactoryLike {
  availability?(options?: Record<string, unknown>): Promise<string>
  capabilities?(): Promise<{ available?: string }>
  create(options?: Record<string, unknown>): Promise<LanguageModelSessionLike>
}

function getLanguageModelApi(): LanguageModelFactoryLike | undefined {
  const host = globalThis as {
    LanguageModel?: LanguageModelFactoryLike
    ai?: { languageModel?: LanguageModelFactoryLike }
  }
  return host.LanguageModel ?? host.ai?.languageModel
}

function toError(error: unknown, fallbackMessage = "Browser Built-in AI failed"): Error {
  if (error instanceof Error) return error
  if (typeof error === "string" && error.length > 0) return new Error(error)
  return new Error(fallbackMessage)
}

function toAbortError(signal?: AbortSignal): Error {
  if (signal?.reason instanceof Error) return signal.reason
  if (typeof DOMException !== "undefined") {
    return new DOMException("The operation was aborted.", "AbortError") as unknown as Error
  }
  const err = new Error("The operation was aborted.")
  err.name = "AbortError"
  return err
}

async function withTimeout<T>(promise: Promise<T>, timeoutMs: number, message: string): Promise<T> {
  if (!Number.isFinite(timeoutMs) || timeoutMs <= 0) {
    return promise
  }
  let timer: ReturnType<typeof setTimeout> | undefined
  try {
    return await Promise.race([
      promise,
      new Promise<never>((_, reject) => {
        timer = setTimeout(() => reject(new Error(message)), timeoutMs)
      }),
    ])
  } finally {
    if (timer !== undefined) clearTimeout(timer)
  }
}

export async function checkBrowserAiAvailability(
  options?: BrowserAiAvailabilityOptions,
): Promise<"available" | "downloadable" | "downloading" | "unavailable"> {
  if (typeof window === "undefined") return "unavailable"
  const api = getLanguageModelApi()
  if (!api) return "unavailable"

  const timeoutMs = options?.timeoutMs ?? DEFAULT_PROBE_TIMEOUT_MS
  const engineOpts = options?.engineOptions
  const availabilityOpts: Record<string, unknown> = {}
  if (engineOpts && "expectedInputs" in engineOpts && engineOpts.expectedInputs !== undefined) {
    availabilityOpts.expectedInputs = engineOpts.expectedInputs
  }
  if (engineOpts && "expectedOutputs" in engineOpts && engineOpts.expectedOutputs !== undefined) {
    availabilityOpts.expectedOutputs = engineOpts.expectedOutputs
  }
  const hasAvailabilityOpts = Object.keys(availabilityOpts).length > 0

  try {
    if (typeof api.availability === "function") {
      const probePromise = hasAvailabilityOpts
        ? api.availability(availabilityOpts)
        : api.availability()
      const status = await withTimeout(
        Promise.resolve(probePromise),
        timeoutMs,
        "Browser Built-in AI availability probe timed out.",
      )
      if (status === "available" || status === "readily") return "available"
      if (status === "downloadable" || status === "after-download") return "downloadable"
      if (status === "downloading") return "downloading"
      return "unavailable"
    }
    if (typeof api.capabilities === "function") {
      const caps = await withTimeout(
        Promise.resolve(api.capabilities()),
        timeoutMs,
        "Browser Built-in AI capabilities probe timed out.",
      )
      if (caps?.available === "readily") return "available"
      if (caps?.available === "after-download") return "downloadable"
    }
  } catch {
    return "unavailable"
  }
  return "unavailable"
}

function toAsyncChunkIterable(
  streamResult: AsyncIterable<string> | ReadableStream<string>,
): AsyncIterable<string> {
  if (Symbol.asyncIterator in streamResult && typeof streamResult[Symbol.asyncIterator] === "function") {
    return streamResult as AsyncIterable<string>
  }
  const readable = streamResult as ReadableStream<string>
  return {
    async *[Symbol.asyncIterator]() {
      const reader = readable.getReader()
      try {
        while (true) {
          const { done, value } = await reader.read()
          if (done) break
          if (value !== undefined) yield value
        }
      } finally {
        reader.releaseLock()
      }
    },
  }
}

/**
 * Create a zero-download Chrome Built-in AI (`LanguageModel`) runner with
 * automatic fallback to another configured local model alias when unavailable or stalled.
 */
export async function createBrowserAiRunner(
  options: BrowserAiEngineOptions,
  callOptions: Record<string, unknown> = {},
): Promise<LocalModelRunner> {
  const name = options.name || "browser-ai"
  if (options.signal?.aborted) {
    const abortErr = toAbortError(options.signal)
    updateModelStatus(name, { status: "error", error: abortErr })
    throw abortErr
  }

  const invokeFallback = async (): Promise<LocalModelRunner> => {
    const fallbackAlias = options.fallback!
    const loadFallback = options.loadFallback!
    updateModelStatus(name, {
      status: "loading",
      progress: 0,
      loadedBytes: 0,
      totalBytes: 0,
      error: undefined,
    })

    const unsubscribe = fallbackAlias !== name
      ? subscribeModelStatus(fallbackAlias, (snap) => {
          updateModelStatus(name, {
            status: snap.status,
            progress: snap.progress,
            loadedBytes: snap.loadedBytes,
            totalBytes: snap.totalBytes,
            file: snap.file,
            device: snap.device,
            dtype: snap.dtype,
            error: snap.error,
          })
        })
      : () => {}

    try {
      const fallbackRunner = await loadFallback(fallbackAlias)
      const current = getModelStatus(name)
      if (current.status !== "ready" && current.status !== "error") {
        updateModelStatus(name, {
          status: "ready",
          progress: 100,
          device: current.device ?? "cpu",
          error: undefined,
        })
      }

      if (fallbackAlias === name) {
        return fallbackRunner
      }

      const origDispose = fallbackRunner.dispose
      return Object.assign(fallbackRunner, {
        dispose: async () => {
          unsubscribe()
          await origDispose?.()
        },
      })
    } catch (error) {
      unsubscribe()
      const err = toError(error)
      updateModelStatus(name, { status: "error", error: err })
      throw err
    }
  }

  updateModelStatus(name, { status: "probing", progress: 0, error: undefined })

  const availability = await checkBrowserAiAvailability({
    timeoutMs: options.probeTimeoutMs,
    engineOptions: options.engineOptions,
  })
  if (availability === "unavailable") {
    if (options.fallback && options.loadFallback) {
      return invokeFallback()
    }
    const err = new Error(
      `Browser Built-in AI ("${name}") is unavailable in this environment`
      + (options.fallback ? " and no fallback loader was provided." : ". Configure `fallback: \"<alias>\"` for automatic local fallback."),
    )
    updateModelStatus(name, { status: "error", error: err })
    throw err
  }

  const api = getLanguageModelApi()!
  updateModelStatus(name, {
    status: availability === "available" ? "loading" : "downloading",
    device: "browser-ai",
    progress: availability === "available" ? 50 : 0,
  })

  const createTimeoutMs = options.createTimeoutMs ?? DEFAULT_CREATE_TIMEOUT_MS
  const createAbort = new AbortController()
  let stallTimer: ReturnType<typeof setTimeout> | undefined
  let lastLoaded = 0

  const onCallerAbort = () => {
    createAbort.abort(toAbortError(options.signal))
  }
  if (options.signal) {
    options.signal.addEventListener("abort", onCallerAbort, { once: true })
  }

  let session: LanguageModelSessionLike
  try {
    session = await new Promise<LanguageModelSessionLike>((resolve, reject) => {
      const armStallTimer = () => {
        if (stallTimer !== undefined) clearTimeout(stallTimer)
        if (!Number.isFinite(createTimeoutMs) || createTimeoutMs <= 0) return
        stallTimer = setTimeout(() => {
          const timeoutErr = new Error(
            `Browser Built-in AI ("${name}") stalled while preparing Gemini Nano (check chrome://on-device-internals or chrome://components, or configure fallback).`,
          )
          createAbort.abort(timeoutErr)
          reject(timeoutErr)
        }, createTimeoutMs)
      }

      const onInternalAbort = () => {
        reject(createAbort.signal.reason instanceof Error ? createAbort.signal.reason : toAbortError(options.signal))
      }
      createAbort.signal.addEventListener("abort", onInternalAbort, { once: true })
      armStallTimer()

      const createPromise = Promise.resolve(
        api.create({
          ...options.engineOptions,
          signal: createAbort.signal,
          monitor(monitor: EventTarget) {
            monitor.addEventListener("downloadprogress", (event: Event) => {
              const progressEvent = event as Event & { loaded?: number; total?: number }
              const loaded = progressEvent.loaded ?? 0
              const total = progressEvent.total && progressEvent.total > 0 ? progressEvent.total : 1
              const progress = Math.min(100, Math.round((loaded / total) * 100))
              if (loaded > lastLoaded) {
                lastLoaded = loaded
                armStallTimer()
              }
              updateModelStatus(name, {
                status: "downloading",
                device: "browser-ai",
                loadedBytes: loaded,
                totalBytes: total,
                progress,
              })
            })
          },
        }),
      )

      createPromise.then(
        (created) => {
          createAbort.signal.removeEventListener("abort", onInternalAbort)
          resolve(created)
        },
        (err) => {
          createAbort.signal.removeEventListener("abort", onInternalAbort)
          reject(err)
        },
      )
    })
  } catch (createError) {
    if (options.signal?.aborted) {
      const abortErr = toAbortError(options.signal)
      updateModelStatus(name, { status: "error", error: abortErr })
      throw abortErr
    }
    if (options.fallback && options.loadFallback) {
      return invokeFallback()
    }
    const err = toError(createError)
    updateModelStatus(name, { status: "error", error: err })
    throw err
  } finally {
    if (stallTimer !== undefined) clearTimeout(stallTimer)
    if (options.signal) {
      options.signal.removeEventListener("abort", onCallerAbort)
    }
  }

  updateModelStatus(name, {
    status: "ready",
    device: "browser-ai",
    progress: 100,
    error: undefined,
  })

  return Object.assign(
    async (...args: unknown[]) => {
      const prompt = String(args[0] ?? "")
      const runOpts = {
        ...callOptions,
        ...(args[1] as Record<string, unknown> | undefined),
      }
      return session.prompt(prompt, runOpts)
    },
    {
      stream: (input: unknown, streamOptions: LocalModelStreamOptions = {}) => {
        const { signal, ...rest } = { ...callOptions, ...streamOptions }
        const queue = createAsyncTokenQueue<LocalModelStreamChunk>(signal)
        if (signal?.aborted) return queue

        void (async () => {
          try {
            const prompt = String(input ?? "")
            if (typeof session.promptStreaming === "function") {
              let accumulated = ""
              const chunks = toAsyncChunkIterable(
                session.promptStreaming(prompt, {
                  ...rest,
                  ...(signal ? { signal } : {}),
                }),
              )
              for await (const chunk of chunks) {
                const text = String(chunk)
                // Handle both cumulative (legacy window.ai) and delta (newer Prompt API) chunks.
                if (accumulated && text.startsWith(accumulated)) {
                  const delta = text.slice(accumulated.length)
                  accumulated = text
                  if (delta) queue.push({ token: delta })
                } else {
                  accumulated += text
                  if (text) queue.push({ token: text })
                }
              }
            } else {
              const full = await session.prompt(prompt, {
                ...rest,
                ...(signal ? { signal } : {}),
              })
              if (full) queue.push({ token: full })
            }
            queue.push({ token: "", done: true })
            queue.close()
          } catch (error) {
            queue.fail(error)
          }
        })()

        return queue
      },
      dispose: async () => {
        await session.destroy?.()
      },
    },
  ) as LocalModelRunner
}
