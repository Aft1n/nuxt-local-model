import { afterEach, describe, expect, it, vi } from "vitest"
import { createBrowserAiRunner, checkBrowserAiAvailability } from "../../src/runtime/engines/browser-ai"
import { createGgufRunner, resolveGgufSource } from "../../src/runtime/engines/gguf"
import { createLiteRtRunner, negotiateLiteRtAccelerator, resetLiteRtCaches } from "../../src/runtime/engines/litert"
import { getModelStatus, resetModelStatuses, updateModelStatus } from "../../src/runtime/shared/model-status"

afterEach(() => {
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
  resetLiteRtCaches()
  resetModelStatuses()
})

describe("litert engine adapter", () => {
  it("rejects server execution with a clear error", async () => {
    await expect(createLiteRtRunner({ source: "/models/mobilenet.tflite" })).rejects.toThrow(
      /browser-first runtime/,
    )
  })

  it("auto-negotiates accelerator, runs compiled model, and moves GPU outputs to wasm", async () => {
    vi.stubGlobal("window", {})
    vi.stubGlobal("navigator", {
      gpu: { requestAdapter: async () => ({}) },
    })

    const wasmTensor = {
      shape: [1, 2],
      toTypedArray: () => new Float32Array([0.8, 0.2]),
      delete: vi.fn(),
    }
    const gpuOutputTensor = {
      moveTo: vi.fn(async () => wasmTensor),
      delete: vi.fn(),
    }
    const compiledModel = {
      run: vi.fn(async () => [gpuOutputTensor]),
      delete: vi.fn(),
    }
    const loadLiteRt = vi.fn(async () => ({}))
    const loadAndCompile = vi.fn(async () => compiledModel)
    class FakeTensor {
      constructor(public data: ArrayBufferView, public shape?: number[]) {}
      delete = vi.fn()
    }

    vi.doMock("@litertjs/core", () => ({
      loadLiteRt,
      loadAndCompile,
      Tensor: FakeTensor,
    }))

    expect(await negotiateLiteRtAccelerator("auto")).toBe("webgpu")

    const runner = await createLiteRtRunner({
      name: "vision",
      source: "/models/mobilenet.tflite",
    })
    const output = (await runner(new Float32Array([1, 2, 3, 4]), { shape: [1, 4] })) as {
      data: Float32Array
      shape: number[]
    }

    expect(loadLiteRt).toHaveBeenCalledWith("/_nuxt-local-model/litert-wasm/")
    expect(loadAndCompile).toHaveBeenCalledWith("/models/mobilenet.tflite", { accelerator: "webgpu" })
    expect(gpuOutputTensor.moveTo).toHaveBeenCalledWith("wasm")
    expect(Array.from(output.data)).toEqual([
      expect.closeTo(0.8, 5),
      expect.closeTo(0.2, 5),
    ])

    await runner.dispose?.()
    expect(compiledModel.delete).toHaveBeenCalledTimes(1)
  })
})

describe("gguf engine adapter", () => {
  it("resolves local paths, URLs, and HF GGUF shorthands while blocking traversal", () => {
    expect(resolveGgufSource("./models/qwen.gguf")).toEqual({
      isRemote: false,
      location: "./models/qwen.gguf",
      assetName: "qwen.gguf",
    })
    expect(resolveGgufSource("Qwen/Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-q4.gguf")).toEqual({
      isRemote: true,
      location: "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-q4.gguf",
      assetName: "qwen2.5-0.5b-q4.gguf",
    })
    expect(() => resolveGgufSource("Qwen/Repo/../../etc/passwd")).toThrow(/Unsafe/)
  })

  it("runs server inference and streaming via node-llama-cpp", async () => {
    const disposeCtx = vi.fn(async () => {})
    const disposeModel = vi.fn(async () => {})
    const promptFn = vi.fn(async (_text: string, opts?: { onTextChunk?: (c: string) => void }) => {
      if (opts?.onTextChunk) {
        opts.onTextChunk("One ")
        opts.onTextChunk("Two")
      }
      return "One Two"
    })

    vi.doMock("node-llama-cpp", () => ({
      getLlama: async () => ({
        loadModel: async () => ({
          createContext: async () => ({
            getSequence: () => ({}),
            dispose: disposeCtx,
          }),
          dispose: disposeModel,
        }),
      }),
      LlamaChatSession: class {
        prompt = promptFn
      },
    }))

    const runner = await createGgufRunner({ source: "./models/local.gguf" })
    expect(await runner("hi")).toBe("One Two")

    const streamed: string[] = []
    for await (const chunk of runner.stream!("hi")) {
      if (chunk.token) streamed.push(chunk.token)
    }
    expect(streamed).toEqual(["One ", "Two"])

    await runner.dispose?.()
    expect(disposeCtx).toHaveBeenCalledTimes(1)
    expect(disposeModel).toHaveBeenCalledTimes(1)
  })

  it("runs browser inference and streaming via @wllama/wllama", async () => {
    vi.stubGlobal("window", {})
    const exit = vi.fn(async () => {})
    const loadModelFromUrl = vi.fn(async (_url: string, params?: { progressCallback?: (p: { loaded: number; total: number }) => void }) => {
      params?.progressCallback?.({ loaded: 50, total: 100 })
    })
    const createCompletion = vi.fn(async (params: { stream?: boolean }) => {
      if (params.stream) {
        return (async function* () {
          yield { choices: [{ text: "Hi" }] }
          yield { choices: [{ text: "!" }] }
        })()
      }
      return { choices: [{ text: "Hi!" }] }
    })
    const createChatCompletion = vi.fn(async () => ({
      choices: [{ message: { content: "Chat ok" } }],
    }))

    vi.doMock("@wllama/wllama", () => ({
      Wllama: class {
        loadModelFromUrl = loadModelFromUrl
        createCompletion = createCompletion
        createChatCompletion = createChatCompletion
        exit = exit
      },
    }))

    const runner = await createGgufRunner({
      name: "chat",
      source: "https://example.com/model.gguf",
    })

    expect(await runner("hello")).toBe("Hi!")
    expect(await runner([{ role: "user", content: "hello" }])).toBe("Chat ok")

    const streamed: string[] = []
    for await (const chunk of runner.stream!("hello")) {
      if (chunk.token) streamed.push(chunk.token)
    }
    expect(streamed).toEqual(["Hi", "!"])

    await runner.dispose?.()
    expect(exit).toHaveBeenCalledTimes(1)
  })
})

describe("browser-ai engine adapter", () => {
  it("falls back automatically when built-in AI is unavailable", async () => {
    expect(await checkBrowserAiAvailability()).toBe("unavailable")
    const fallbackRunner = Object.assign(async () => "from-fallback", {})
    const loadFallback = vi.fn(async () => fallbackRunner)

    const runner = await createBrowserAiRunner({
      name: "summarize",
      fallback: "chat",
      loadFallback,
    })

    expect(loadFallback).toHaveBeenCalledWith("chat")
    expect(await runner("hello")).toBe("from-fallback")
  })

  it("uses LanguageModel Prompt API and normalizes cumulative streaming chunks", async () => {
    vi.stubGlobal("window", {})
    const destroy = vi.fn()
    vi.stubGlobal("LanguageModel", {
      availability: vi.fn(async () => "available"),
      create: vi.fn(async () => ({
        prompt: vi.fn(async (text: string) => `Echo:${text}`),
        promptStreaming: async function* () {
          yield "Hello"
          yield "Hello world"
        },
        destroy,
      })),
    })

    expect(await checkBrowserAiAvailability()).toBe("available")

    const runner = await createBrowserAiRunner({ name: "summarize" })
    expect(await runner("test")).toBe("Echo:test")

    const tokens: string[] = []
    for await (const chunk of runner.stream!("test")) {
      if (chunk.token) tokens.push(chunk.token)
    }
    expect(tokens).toEqual(["Hello", " world"])

    await runner.dispose?.()
    expect(destroy).toHaveBeenCalledTimes(1)
  })

  it("times out hanging LanguageModel.availability probes as unavailable", async () => {
    vi.stubGlobal("window", {})
    vi.stubGlobal("LanguageModel", {
      availability: vi.fn(() => new Promise<string>(() => {})),
      create: vi.fn(),
    })

    expect(await checkBrowserAiAvailability({ timeoutMs: 30 })).toBe("unavailable")
  })

  it("falls back when downloadprogress stalls at 0% and mirrors fallback status", async () => {
    vi.stubGlobal("window", {})
    let capturedSignal: AbortSignal | undefined
    vi.stubGlobal("LanguageModel", {
      availability: vi.fn(async () => "downloadable"),
      create: vi.fn((opts?: { signal?: AbortSignal; monitor?: (target: EventTarget) => void }) => {
        capturedSignal = opts?.signal
        const target = new EventTarget()
        opts?.monitor?.(target)
        const progressEvt = new Event("downloadprogress") as Event & { loaded: number; total: number }
        progressEvt.loaded = 0
        progressEvt.total = 1
        target.dispatchEvent(progressEvt)
        return new Promise(() => {})
      }),
    })

    const fallbackDispose = vi.fn(async () => {})
    const loadFallback = vi.fn(async (alias: string) => {
      updateModelStatus(alias, { status: "downloading", progress: 65, device: "wasm" })
      expect(getModelStatus("summarize").status).toBe("downloading")
      expect(getModelStatus("summarize").progress).toBe(65)
      updateModelStatus(alias, { status: "ready", progress: 100, device: "wasm" })
      return Object.assign(async () => "from-stalled-fallback", { dispose: fallbackDispose })
    })

    const runner = await createBrowserAiRunner({
      name: "summarize",
      fallback: "localChat",
      createTimeoutMs: 40,
      loadFallback,
    })

    expect(capturedSignal?.aborted).toBe(true)
    expect(loadFallback).toHaveBeenCalledWith("localChat")
    expect(getModelStatus("summarize").status).toBe("ready")
    expect(getModelStatus("summarize").progress).toBe(100)
    expect(getModelStatus("summarize").device).toBe("wasm")
    expect(await runner("hi")).toBe("from-stalled-fallback")

    await runner.dispose?.()
    expect(fallbackDispose).toHaveBeenCalledTimes(1)
  })

  it("falls back on create() rejection and marks status ready when fallback is silent", async () => {
    vi.stubGlobal("window", {})
    vi.stubGlobal("LanguageModel", {
      availability: vi.fn(async () => "available"),
      create: vi.fn(async () => {
        throw new Error("NotAllowedError: user gesture required")
      }),
    })

    const loadFallback = vi.fn(async () => Object.assign(async () => "silent-fallback", {}))

    const runner = await createBrowserAiRunner({
      name: "summarize",
      fallback: "server-fallback",
      loadFallback,
    })

    expect(loadFallback).toHaveBeenCalledWith("server-fallback")
    expect(getModelStatus("summarize").status).toBe("ready")
    expect(getModelStatus("summarize").progress).toBe(100)
    expect(await runner("hi")).toBe("silent-fallback")
  })

  it("streams from ReadableStream-based promptStreaming responses", async () => {
    vi.stubGlobal("window", {})
    const readable = new ReadableStream<string>({
      start(controller) {
        controller.enqueue("First ")
        controller.enqueue("second")
        controller.close()
      },
    })
    // Ensure we exercise getReader() fallback rather than native Symbol.asyncIterator if present.
    const readerOnlyStream = {
      getReader: () => readable.getReader(),
    } as unknown as ReadableStream<string>

    vi.stubGlobal("LanguageModel", {
      availability: vi.fn(async () => "available"),
      create: vi.fn(async () => ({
        prompt: vi.fn(async () => "First second"),
        promptStreaming: () => readerOnlyStream,
      })),
    })

    const runner = await createBrowserAiRunner({ name: "summarize" })
    const tokens: string[] = []
    for await (const chunk of runner.stream!("hello")) {
      if (chunk.token) tokens.push(chunk.token)
    }
    expect(tokens).toEqual(["First ", "second"])
  })
})
