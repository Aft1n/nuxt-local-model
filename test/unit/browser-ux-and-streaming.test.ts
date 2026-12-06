import { effectScope } from "vue"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { useLocalModelStatus } from "../../src/runtime/composables/useLocalModelStatus"
import {
  createTransformersProgressHandler,
  negotiateBrowserExecution,
  resetModelStatuses,
  updateModelStatus,
} from "../../src/runtime/shared/model-status"
import { serializeWorkerTransferable } from "../../src/runtime/shared/serialize"
import { runPipelineStream } from "../../src/runtime/shared/stream-helper"

const { TextStreamerMock } = vi.hoisted(() => ({
  TextStreamerMock: class {
    callback_function?: (token: string) => void
    constructor(_tokenizer: unknown, opts: { callback_function?: (token: string) => void }) {
      this.callback_function = opts.callback_function
    }
  },
}))

vi.mock("@huggingface/transformers", () => ({
  TextStreamer: TextStreamerMock,
}))

describe("browser UX: reactive status & WebGPU auto-negotiation", () => {
  beforeEach(() => {
    resetModelStatuses()
  })

  afterEach(() => {
    vi.unstubAllGlobals()
  })

  it("aggregates multi-file download progress and updates reactive Vue refs", () => {
    const scope = effectScope()
    const state = scope.run(() => useLocalModelStatus("embedding"))!

    expect(state.status.value).toBe("idle")
    expect(state.progress.value).toBe(0)

    const onProgress = createTransformersProgressHandler("embedding")
    onProgress({ status: "progress", file: "tokenizer.json", loaded: 50, total: 100 })
    onProgress({ status: "progress", file: "model.onnx", loaded: 50, total: 300 })

    expect(state.status.value).toBe("downloading")
    expect(state.isLoading.value).toBe(true)
    expect(state.loadedBytes.value).toBe(100)
    expect(state.totalBytes.value).toBe(400)
    expect(state.progress.value).toBe(25)

    onProgress({ status: "ready" })
    expect(state.status.value).toBe("ready")
    expect(state.isReady.value).toBe(true)
    expect(state.progress.value).toBe(100)

    scope.stop()

    // Disposed scope must stop updating.
    updateModelStatus("embedding", { progress: 12 })
    expect(state.progress.value).toBe(100)
  })

  it("negotiates WebGPU vs WASM and picks dtype by navigator.deviceMemory", async () => {
    vi.stubGlobal("navigator", {
      gpu: { requestAdapter: async () => ({ name: "mock-gpu" }) },
      deviceMemory: 8,
    })
    const highMem = await negotiateBrowserExecution()
    expect(highMem.device).toBe("webgpu")
    expect(highMem.dtype).toBe("fp16")

    vi.stubGlobal("navigator", {
      gpu: { requestAdapter: async () => ({ name: "mock-gpu" }) },
      deviceMemory: 2,
    })
    const lowMem = await negotiateBrowserExecution()
    expect(lowMem.device).toBe("webgpu")
    expect(lowMem.dtype).toBe("q4")

    vi.stubGlobal("navigator", {
      gpu: { requestAdapter: async () => null },
    })
    const fallback = await negotiateBrowserExecution()
    expect(fallback.device).toBe("wasm")
    expect(fallback.dtype).toBe("q8")

    const explicit = await negotiateBrowserExecution({ device: "wasm", dtype: "fp32" })
    expect(explicit.device).toBe("wasm")
    expect(explicit.dtype).toBe("fp32")
  })
})

describe("streaming generation & zero-copy transferable serialization", () => {
  it("streams tokens from Transformers TextStreamer as an AsyncIterable", async () => {
    const pipeline = Object.assign(
      async (_prompt: unknown, opts?: unknown) => {
        const streamer = (opts as { streamer?: { callback_function?: (t: string) => void } } | undefined)?.streamer
        streamer?.callback_function?.("Hello")
        streamer?.callback_function?.(" world")
        return [{ generated_text: "Hello world" }]
      },
      { tokenizer: {} },
    )

    const tokens: string[] = []
    for await (const chunk of runPipelineStream(pipeline, "Hi")) {
      if (chunk.token) tokens.push(chunk.token)
    }

    expect(tokens).toEqual(["Hello", " world"])
  })

  it("preserves TypedArrays, copies sub-views safely, and deduplicates transfer buffers", () => {
    const slab = new Float32Array([1, 2, 3, 4])
    const subView = slab.subarray(1, 3)
    const whole = new Int32Array([7, 8])

    const { value, transfer } = serializeWorkerTransferable({
      tensor: { data: subView, dims: [1, 2], type: "float32" },
      alias: whole,
      dup: whole,
    })

    const typed = value as {
      tensor: { data: Float32Array }
      alias: Int32Array
      dup: Int32Array
    }
    expect(typed.tensor.data).toBeInstanceOf(Float32Array)
    expect(Array.from(typed.tensor.data)).toEqual([2, 3])
    // Sub-view must have been copied to its own buffer so `slab.buffer` is untouched.
    expect(typed.tensor.data.buffer).not.toBe(slab.buffer)
    expect(typed.alias).toBeInstanceOf(Int32Array)
    // Shared ArrayBuffer is listed once in the transfer list.
    expect(transfer).toHaveLength(2)
  })
})
