import type { LocalModelRunner, LocalModelStreamChunk, LocalModelStreamOptions } from "../types"
import { updateModelStatus } from "../shared/model-status"
import { createAsyncTokenQueue } from "../shared/stream-helper"

export interface BrowserAiEngineOptions {
  name?: string
  fallback?: string
  engineOptions?: Record<string, unknown>
  loadFallback?: (alias: string) => Promise<LocalModelRunner>
}

interface LanguageModelSessionLike {
  prompt(input: string, options?: { signal?: AbortSignal } & Record<string, unknown>): Promise<string>
  promptStreaming?(input: string, options?: { signal?: AbortSignal } & Record<string, unknown>): AsyncIterable<string>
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

export async function checkBrowserAiAvailability(): Promise<"available" | "downloadable" | "downloading" | "unavailable"> {
  if (typeof window === "undefined") return "unavailable"
  const api = getLanguageModelApi()
  if (!api) return "unavailable"

  try {
    if (typeof api.availability === "function") {
      const status = await api.availability()
      if (status === "available" || status === "readily") return "available"
      if (status === "downloadable" || status === "after-download") return "downloadable"
      if (status === "downloading") return "downloading"
      return "unavailable"
    }
    if (typeof api.capabilities === "function") {
      const caps = await api.capabilities()
      if (caps?.available === "readily") return "available"
      if (caps?.available === "after-download") return "downloadable"
    }
  } catch {
    return "unavailable"
  }
  return "unavailable"
}

/**
 * Create a zero-download Chrome Built-in AI (`LanguageModel`) runner with
 * automatic fallback to another configured local model alias when unavailable.
 */
export async function createBrowserAiRunner(
  options: BrowserAiEngineOptions,
  callOptions: Record<string, unknown> = {},
): Promise<LocalModelRunner> {
  const name = options.name || "browser-ai"
  updateModelStatus(name, { status: "probing", progress: 0, error: undefined })

  const availability = await checkBrowserAiAvailability()
  if (availability === "unavailable") {
    if (options.fallback && options.loadFallback) {
      return options.loadFallback(options.fallback)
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

  const session = await api.create({
    ...options.engineOptions,
    monitor(monitor: EventTarget) {
      monitor.addEventListener("downloadprogress", (event: Event) => {
        const progressEvent = event as Event & { loaded?: number; total?: number }
        const loaded = progressEvent.loaded ?? 0
        const total = progressEvent.total ?? 1
        const progress = total > 0 ? Math.min(100, Math.round((loaded / total) * 100)) : 0
        updateModelStatus(name, {
          status: "downloading",
          device: "browser-ai",
          loadedBytes: loaded,
          totalBytes: total,
          progress,
        })
      })
    },
  })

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
              for await (const chunk of session.promptStreaming(prompt, {
                ...rest,
                ...(signal ? { signal } : {}),
              })) {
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
