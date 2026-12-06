import type { LocalModelDevice, LocalModelRunner } from "../types"
import { updateModelStatus } from "../shared/model-status"

export type LiteRtAccelerator = "auto" | "webgpu" | "webnn" | "wasm"

export interface LiteRtEngineOptions {
  name?: string
  source: string
  accelerator?: LiteRtAccelerator
  wasmPath?: string
  engineOptions?: Record<string, unknown>
}

interface LiteRtTensorLike {
  shape?: readonly number[]
  type?: { dimensions?: readonly number[] }
  moveTo?(accelerator: "wasm" | "webgpu" | "webnn"): Promise<LiteRtTensorLike>
  toTypedArray?(): ArrayBufferView
  delete?(): void
}

interface LiteRtCompiledModelLike {
  run(input: unknown): Promise<LiteRtTensorLike[] | Record<string, LiteRtTensorLike>>
  delete?(): void
  dispose?(): Promise<void> | void
}

interface LiteRtModuleLike {
  loadLiteRt(wasmPath: string, options?: Record<string, unknown>): Promise<unknown>
  loadAndCompile(source: string | URL | Uint8Array, compileOptions?: Record<string, unknown>): Promise<LiteRtCompiledModelLike>
  Tensor: new (data: ArrayBufferView, shape?: number[]) => LiteRtTensorLike
}

export const DEFAULT_LITERT_WASM_PATH = "/_nuxt-local-model/litert-wasm/"

const wasmInitCache = new Map<string, Promise<unknown>>()
const compiledModelCache = new Map<string, Promise<LiteRtCompiledModelLike>>()
const compiledModelRefs = new Map<Promise<LiteRtCompiledModelLike>, number>()

export function resetLiteRtCaches(): void {
  wasmInitCache.clear()
  compiledModelCache.clear()
  compiledModelRefs.clear()
}

export async function negotiateLiteRtAccelerator(
  preferred: LiteRtAccelerator = "auto",
): Promise<"webgpu" | "webnn" | "wasm"> {
  if (preferred !== "auto") return preferred

  const nav = (globalThis as {
    navigator?: {
      gpu?: { requestAdapter?: () => Promise<unknown> }
      ml?: { createContext?: () => Promise<unknown> }
    }
  }).navigator

  if (nav?.gpu && typeof nav.gpu.requestAdapter === "function") {
    try {
      const adapter = await nav.gpu.requestAdapter()
      if (adapter) return "webgpu"
    } catch {
      // Fall through to WebNN / WASM.
    }
  }

  if (nav?.ml && typeof nav.ml.createContext === "function") {
    try {
      const ctx = await nav.ml.createContext()
      if (ctx) return "webnn"
    } catch {
      // Fall through to WASM.
    }
  }

  return "wasm"
}

function normalizeTensorInput(
  ortLite: LiteRtModuleLike,
  raw: unknown,
  defaultShape?: number[],
): LiteRtTensorLike {
  if (raw && typeof raw === "object" && "liteRtTensorHandle" in raw) {
    return raw as LiteRtTensorLike
  }
  if (ArrayBuffer.isView(raw)) {
    return new ortLite.Tensor(raw, defaultShape)
  }
  if (raw && typeof raw === "object" && "data" in raw && ArrayBuffer.isView((raw as { data: unknown }).data)) {
    const entry = raw as { data: ArrayBufferView; shape?: number[] }
    return new ortLite.Tensor(entry.data, entry.shape ?? defaultShape)
  }
  throw new TypeError("LiteRT input must be a TypedArray, `{ data, shape }`, or a record of them.")
}

async function materializeOutputTensor(tensor: LiteRtTensorLike): Promise<{
  data: ArrayBufferView
  shape: readonly number[]
}> {
  let hostTensor = tensor
  if (typeof tensor.moveTo === "function") {
    try {
      hostTensor = await tensor.moveTo("wasm")
    } catch {
      hostTensor = tensor
    }
  }
  const data = typeof hostTensor.toTypedArray === "function"
    ? hostTensor.toTypedArray()
    : new Float32Array(0)
  const shape = hostTensor.shape ?? hostTensor.type?.dimensions ?? []
  if (hostTensor !== tensor) {
    hostTensor.delete?.()
  }
  tensor.delete?.()
  return { data, shape }
}

/**
 * Create a browser `.tflite` runner backed by Google's `@litertjs/core`.
 * Optional peer dependency: loaded dynamically so apps not using LiteRT pay 0 bytes.
 */
export async function createLiteRtRunner(
  options: LiteRtEngineOptions,
  callOptions: Record<string, unknown> = {},
): Promise<LocalModelRunner> {
  if (typeof window === "undefined") {
    throw new Error(
      `LiteRT engine ("${options.source}") is a browser-first runtime (WebGPU/WebNN/WASM) and cannot run on the server.`,
    )
  }

  const name = options.name || options.source
  updateModelStatus(name, { status: "probing", progress: 0, error: undefined })

  let litert: LiteRtModuleLike
  try {
    // @ts-ignore — optional peer dependency; resolved at runtime if installed.
    litert = (await import(/* @vite-ignore */ "@litertjs/core")) as LiteRtModuleLike
  } catch (cause) {
    const err = new Error(
      "LiteRT models require the optional peer dependency `@litertjs/core`. Install it to run `.tflite` models in the browser.",
      { cause },
    )
    updateModelStatus(name, { status: "error", error: err })
    throw err
  }

  const accelerator = await negotiateLiteRtAccelerator(options.accelerator ?? "auto")
  const wasmPath = options.wasmPath || DEFAULT_LITERT_WASM_PATH
  updateModelStatus(name, {
    status: "downloading",
    device: accelerator as LocalModelDevice,
    progress: 10,
  })

  if (!wasmInitCache.has(wasmPath)) {
    wasmInitCache.set(
      wasmPath,
      litert.loadLiteRt(wasmPath).catch((error) => {
        wasmInitCache.delete(wasmPath)
        throw error
      }),
    )
  }

  const cacheKey = `${options.source}::${accelerator}::${wasmPath}`
  let pending = compiledModelCache.get(cacheKey)
  if (!pending) {
    pending = (async () => {
      await wasmInitCache.get(wasmPath)
      updateModelStatus(name, { status: "loading", progress: 50 })
      return litert.loadAndCompile(options.source, {
        accelerator,
        ...options.engineOptions,
      })
    })().catch((error) => {
      if (compiledModelCache.get(cacheKey) === pending) {
        compiledModelCache.delete(cacheKey)
      }
      compiledModelRefs.delete(pending!)
      updateModelStatus(name, {
        status: "error",
        error: error instanceof Error ? error : new Error(String(error)),
      })
      throw error
    })
    compiledModelCache.set(cacheKey, pending)
    compiledModelRefs.set(pending, 1)
  } else {
    compiledModelRefs.set(pending, (compiledModelRefs.get(pending) ?? 0) + 1)
  }

  const handle = pending
  const model = await handle
  updateModelStatus(name, {
    status: "ready",
    progress: 100,
    device: accelerator as LocalModelDevice,
    error: undefined,
  })

  let disposed = false
  return Object.assign(
    async (...args: unknown[]) => {
      const rawInput = args[0]
      const runOpts = {
        ...callOptions,
        ...(args[1] as Record<string, unknown> | undefined),
      } as { shape?: number[]; raw?: boolean }

      const createdInputs: LiteRtTensorLike[] = []
      try {
        let preparedInput: unknown
        if (Array.isArray(rawInput)) {
          preparedInput = rawInput.map((item) => {
            const t = normalizeTensorInput(litert, item, runOpts.shape)
            createdInputs.push(t)
            return t
          })
        } else if (
          rawInput
          && typeof rawInput === "object"
          && !ArrayBuffer.isView(rawInput)
          && !("data" in rawInput)
          && !("liteRtTensorHandle" in rawInput)
        ) {
          preparedInput = Object.fromEntries(
            Object.entries(rawInput as Record<string, unknown>).map(([key, value]) => {
              const t = normalizeTensorInput(litert, value, runOpts.shape)
              createdInputs.push(t)
              return [key, t]
            }),
          )
        } else {
          const t = normalizeTensorInput(litert, rawInput, runOpts.shape)
          createdInputs.push(t)
          preparedInput = t
        }

        const outputs = await model.run(preparedInput)
        if (runOpts.raw) return outputs

        if (Array.isArray(outputs)) {
          const materialized = await Promise.all(outputs.map(materializeOutputTensor))
          return materialized.length === 1 ? materialized[0] : materialized
        }
        const entries = await Promise.all(
          Object.entries(outputs).map(async ([key, tensor]) => [key, await materializeOutputTensor(tensor)] as const),
        )
        return Object.fromEntries(entries)
      } finally {
        for (const t of createdInputs) {
          t.delete?.()
        }
      }
    },
    {
      dispose: async () => {
        if (disposed) return
        disposed = true
        const holders = compiledModelRefs.get(handle)
        if (holders === undefined) return
        if (holders > 1) {
          compiledModelRefs.set(handle, holders - 1)
          return
        }
        compiledModelRefs.delete(handle)
        if (compiledModelCache.get(cacheKey) === handle) {
          compiledModelCache.delete(cacheKey)
        }
        model.delete?.()
        await model.dispose?.()
      },
    },
  ) as LocalModelRunner
}
