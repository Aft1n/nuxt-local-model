import { describe, expect, it, vi } from "vitest"
import { resolveDecisionAdapter } from "../../src/runtime/shared/decision-adapter"
import { loadLocalModel } from "../../src/runtime/shared/local-model"

const { pipelineMock } = vi.hoisted(() => ({
  pipelineMock: vi.fn(),
}))

vi.mock("@huggingface/transformers", () => ({
  env: {
    cacheDir: "",
    localModelPath: "",
    allowRemoteModels: true,
    allowLocalModels: true,
  },
  pipeline: pipelineMock,
}))

describe("security & efficiency hardening", () => {
  it("blocks custom string adapter specifiers in browser mode", async () => {
    await expect(
      resolveDecisionAdapter("./custom-adapter.js", { allowCustomSpecifier: false }),
    ).rejects.toThrow(/cannot be loaded dynamically in the browser/)
  })

  it("blocks remote/data/blob URL schemes in server adapter specifiers", async () => {
    await expect(
      resolveDecisionAdapter("https://evil.example/adapter.js", { allowCustomSpecifier: true }),
    ).rejects.toThrow(/disallowed URL scheme/)
    await expect(
      resolveDecisionAdapter("data:text/javascript,export default () => {}", { allowCustomSpecifier: true }),
    ).rejects.toThrow(/disallowed URL scheme/)
  })

  it("preserves per-caller callOptions and ref-counts disposal on cached pipelines", async () => {
    const dispose = vi.fn()
    const underlying = Object.assign(
      vi.fn(async (input: unknown, opts: unknown) => ({ input, opts })),
      { dispose },
    )
    pipelineMock.mockResolvedValueOnce(underlying)

    const config = {
      cacheDir: "./test-cache-refcount",
      models: {
        embed: {
          task: "feature-extraction" as const,
          model: "Xenova/all-MiniLM-L6-v2",
        },
      },
    }

    const first = await loadLocalModel("embed", config, { pooling: "cls" })
    const second = await loadLocalModel("embed", config, { pooling: "mean", normalize: true })

    expect(pipelineMock).toHaveBeenCalledTimes(1)
    expect(await first("a")).toEqual({ input: "a", opts: { pooling: "cls" } })
    expect(await second("b")).toEqual({ input: "b", opts: { pooling: "mean", normalize: true } })

    await first.dispose?.()
    expect(dispose).not.toHaveBeenCalled()

    await second.dispose?.()
    expect(dispose).toHaveBeenCalledTimes(1)
  })
})
