import type { LocalModelRunner, LocalModelStreamChunk, LocalModelStreamOptions } from "../types"
import { fetchCachedRemoteBytes } from "../shared/decision-cache"
import { DEFAULT_WEIGHTS_FETCH_TIMEOUT_MS } from "../shared/decision-ort"
import { assertSafeRelativePath, hasUnsafePathSegment, isHttpUrl } from "../shared/decision-source"
import { updateModelStatus } from "../shared/model-status"
import { createAsyncTokenQueue } from "../shared/stream-helper"

export const DEFAULT_WLLAMA_WASM_PATH = "/_nuxt-local-model/wllama-wasm/wllama.wasm"

export interface GgufEngineOptions {
  name?: string
  source: string
  cacheDir?: string
  wasmPath?: string
  integrity?: string
  engineOptions?: Record<string, unknown>
}

interface NodeLlamaContextLike {
  getSequence(): unknown
  dispose?(): Promise<void> | void
}

interface NodeLlamaModelLike {
  createContext(options?: Record<string, unknown>): Promise<NodeLlamaContextLike>
  dispose?(): Promise<void> | void
}

interface NodeLlamaSessionLike {
  prompt(text: string, options?: Record<string, unknown>): Promise<string>
}

interface NodeLlamaModuleLike {
  getLlama(options?: Record<string, unknown>): Promise<{
    loadModel(options: { modelPath: string } & Record<string, unknown>): Promise<NodeLlamaModelLike>
  }>
  LlamaChatSession: new (options: { contextSequence: unknown }) => NodeLlamaSessionLike
}

interface WllamaInstanceLike {
  loadModelFromUrl(url: string, params?: Record<string, unknown>): Promise<void>
  createCompletion(params: Record<string, unknown>): Promise<unknown>
  createChatCompletion(params: Record<string, unknown>): Promise<unknown>
  exit?(): Promise<void>
}

interface WllamaModuleLike {
  Wllama: new (paths: Record<string, string>, config?: Record<string, unknown>) => WllamaInstanceLike
}

/**
 * Resolve a GGUF `source` into either a local filesystem path or a download URL.
 * Supports local paths (`./model.gguf`), `https://...`, or Hugging Face file
 * shorthands (`owner/repo/model.gguf` or `owner/repo@rev/model.gguf`).
 */
export function resolveGgufSource(source: string): { isRemote: boolean; location: string; assetName: string } {
  const trimmed = source.trim()
  if (!trimmed) {
    throw new Error("GGUF model source must be non-empty.")
  }

  if (isHttpUrl(trimmed)) {
    const assetName = trimmed.split("?")[0]?.split("/").pop() || "model.gguf"
    return { isRemote: true, location: trimmed, assetName }
  }

  // Local path forms stay local.
  if (/^[./\\~]/.test(trimmed) || trimmed.includes("\\")) {
    const assetName = trimmed.split(/[/\\]/).pop() || "model.gguf"
    return { isRemote: false, location: trimmed, assetName }
  }

  if (trimmed.includes("://")) {
    throw new Error(`Unsupported GGUF source protocol in "${source}".`)
  }

  const slashParts = trimmed.split("/")
  if (slashParts.length < 3) {
    throw new Error(
      `Invalid Hugging Face GGUF source "${source}". Expected "owner/repo/file.gguf" (or a local path / https:// URL).`,
    )
  }

  const owner = slashParts[0]!
  const repoAndRev = slashParts[1]!
  const filePath = slashParts.slice(2).join("/")
  const [repo, rev = "main"] = repoAndRev.split("@") as [string, string | undefined]

  if (
    hasUnsafePathSegment(owner)
    || hasUnsafePathSegment(repo)
    || hasUnsafePathSegment(rev)
    || hasUnsafePathSegment(filePath)
  ) {
    throw new Error(`Unsafe path segment in GGUF source "${source}".`)
  }

  const safeFile = assertSafeRelativePath(filePath, "GGUF file")
  const assetName = safeFile.split("/").pop() || "model.gguf"
  return {
    isRemote: true,
    location: `https://huggingface.co/${owner}/${repo}/resolve/${rev}/${safeFile}`,
    assetName,
  }
}

async function resolveServerGgufPath(options: GgufEngineOptions): Promise<string> {
  const resolved = resolveGgufSource(options.source)
  if (!resolved.isRemote) return resolved.location

  const cacheDir = options.cacheDir?.trim() || "./.ai-models"
  // Download and verify once into cacheDir so `node-llama-cpp` receives a local file path.
  await fetchCachedRemoteBytes({
    url: resolved.location,
    assetName: resolved.assetName,
    isPrimaryModel: true,
    cache: true,
    cacheDir,
    integrity: options.integrity,
    timeoutMs: DEFAULT_WEIGHTS_FETCH_TIMEOUT_MS,
    context: "GGUF model",
  })

  const [{ resolve }, subtleResult] = await Promise.all([
    import(/* @vite-ignore */ "node:path"),
    globalThis.crypto.subtle.digest("SHA-256", new TextEncoder().encode(resolved.location)),
  ])
  let hex = ""
  const bytes = new Uint8Array(subtleResult)
  for (let i = 0; i < bytes.length; i += 1) hex += bytes[i]!.toString(16).padStart(2, "0")
  const safeAsset = assertSafeRelativePath(resolved.assetName, "cached asset").replace(/\//g, "_")
  return resolve(cacheDir, "decision-models", hex.slice(0, 24), safeAsset)
}

async function createServerGgufRunner(
  options: GgufEngineOptions,
  callOptions: Record<string, unknown>,
): Promise<LocalModelRunner> {
  let llamaMod: NodeLlamaModuleLike
  try {
    // @ts-ignore — optional peer dependency.
    llamaMod = (await import(/* @vite-ignore */ "node-llama-cpp")) as NodeLlamaModuleLike
  } catch (cause) {
    throw new Error(
      "Server GGUF models require the optional peer dependency `node-llama-cpp`. Install it to run `.gguf` models on the server.",
      { cause },
    )
  }

  const modelPath = await resolveServerGgufPath(options)
  const llama = await llamaMod.getLlama()
  const model = await llama.loadModel({
    modelPath,
    ...options.engineOptions,
  })
  const context = await model.createContext()
  const session = new llamaMod.LlamaChatSession({
    contextSequence: context.getSequence(),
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
            await session.prompt(String(input ?? ""), {
              ...rest,
              ...(signal ? { signal } : {}),
              onTextChunk: (token: string) => {
                if (token) queue.push({ token })
              },
            })
            queue.push({ token: "", done: true })
            queue.close()
          } catch (error) {
            queue.fail(error)
          }
        })()

        return queue
      },
      dispose: async () => {
        await context.dispose?.()
        await model.dispose?.()
      },
    },
  ) as LocalModelRunner
}

async function createBrowserGgufRunner(
  options: GgufEngineOptions,
  callOptions: Record<string, unknown>,
): Promise<LocalModelRunner> {
  const name = options.name || options.source
  updateModelStatus(name, { status: "probing", progress: 0, error: undefined })

  let wllamaMod: WllamaModuleLike
  try {
    // @ts-ignore — optional peer dependency.
    wllamaMod = (await import(/* @vite-ignore */ "@wllama/wllama")) as WllamaModuleLike
  } catch (cause) {
    const err = new Error(
      "Browser GGUF models require the optional peer dependency `@wllama/wllama`. Install it to run `.gguf` models in the browser.",
      { cause },
    )
    updateModelStatus(name, { status: "error", error: err })
    throw err
  }

  const resolved = resolveGgufSource(options.source)
  const wasmUrl = options.wasmPath || DEFAULT_WLLAMA_WASM_PATH
  const wllama = new wllamaMod.Wllama({ default: wasmUrl }, options.engineOptions)

  updateModelStatus(name, { status: "downloading", device: "wasm", progress: 0 })
  try {
    await wllama.loadModelFromUrl(resolved.location, {
      useCache: true,
      progressCallback: ({ loaded, total }: { loaded: number; total: number }) => {
        const progress = total > 0 ? Math.min(100, Math.round((loaded / total) * 100)) : 0
        updateModelStatus(name, {
          status: "downloading",
          device: "wasm",
          loadedBytes: loaded,
          totalBytes: total,
          progress,
        })
      },
    })
  } catch (error) {
    updateModelStatus(name, {
      status: "error",
      error: error instanceof Error ? error : new Error(String(error)),
    })
    throw error
  }

  updateModelStatus(name, { status: "ready", device: "wasm", progress: 100, error: undefined })

  const runCompletion = async (input: unknown, opts: Record<string, unknown>) => {
    if (Array.isArray(input)) {
      const response = await wllama.createChatCompletion({
        messages: input,
        stream: false,
        ...opts,
      }) as { choices?: Array<{ message?: { content?: string } }> }
      return response?.choices?.[0]?.message?.content ?? ""
    }
    const response = await wllama.createCompletion({
      prompt: String(input ?? ""),
      stream: false,
      ...opts,
    }) as { choices?: Array<{ text?: string }> }
    return response?.choices?.[0]?.text ?? ""
  }

  return Object.assign(
    async (...args: unknown[]) => {
      const runOpts = {
        ...callOptions,
        ...(args[1] as Record<string, unknown> | undefined),
      }
      return runCompletion(args[0], runOpts)
    },
    {
      stream: (input: unknown, streamOptions: LocalModelStreamOptions = {}) => {
        const { signal, ...rest } = { ...callOptions, ...streamOptions }
        const queue = createAsyncTokenQueue<LocalModelStreamChunk>(signal)
        if (signal?.aborted) return queue

        void (async () => {
          try {
            if (Array.isArray(input)) {
              const iterable = await wllama.createChatCompletion({
                messages: input,
                stream: true,
                ...(signal ? { abortSignal: signal } : {}),
                ...rest,
              }) as AsyncIterable<{ choices?: Array<{ delta?: { content?: string | null } }> }>
              for await (const chunk of iterable) {
                const token = chunk.choices?.[0]?.delta?.content
                if (token) queue.push({ token })
              }
            } else {
              const iterable = await wllama.createCompletion({
                prompt: String(input ?? ""),
                stream: true,
                ...(signal ? { abortSignal: signal } : {}),
                ...rest,
              }) as AsyncIterable<{ choices?: Array<{ text?: string }> }>
              for await (const chunk of iterable) {
                const token = chunk.choices?.[0]?.text
                if (token) queue.push({ token })
              }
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
        await wllama.exit?.()
      },
    },
  ) as LocalModelRunner
}

/**
 * Create a universal GGUF runner (`node-llama-cpp` on server, `@wllama/wllama` in browser).
 */
export async function createGgufRunner(
  options: GgufEngineOptions,
  callOptions: Record<string, unknown> = {},
): Promise<LocalModelRunner> {
  if (typeof window === "undefined") {
    return createServerGgufRunner(options, callOptions)
  }
  return createBrowserGgufRunner(options, callOptions)
}
