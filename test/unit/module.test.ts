import { beforeEach, describe, expect, it, vi } from "vitest"
import module from "../../src/module"
import type { LocalModelRuntimeConfig } from "../../src/runtime/types"

const {
  addTypeTemplate,
  addImports,
  addPlugin,
  addServerPlugin,
  createResolver,
  resolvePath,
  setLocalModelRuntimeConfig,
  loadLocalModel,
  existsSync,
} = vi.hoisted(() => ({
  addTypeTemplate: vi.fn(),
  addImports: vi.fn(),
  addPlugin: vi.fn(),
  addServerPlugin: vi.fn(),
  createResolver: vi.fn(() => ({
    resolve: (path: string) => `/resolved${path}`,
  })),
  resolvePath: vi.fn(async (path: string) => `/resolved${path}`),
  setLocalModelRuntimeConfig: vi.fn(),
  loadLocalModel: vi.fn(),
  existsSync: vi.fn((path: string) =>
    path.endsWith("worker.js") || path.endsWith("wasm") || path.endsWith("esm/wasm"),
  ),
}))

vi.mock("@nuxt/kit", () => ({
  defineNuxtModule: <T>(config: T) => config,
  addTypeTemplate,
  addImports,
  addServerPlugin,
  addPlugin,
  createResolver,
  resolvePath,
}))

vi.mock("node:fs", () => ({
  existsSync,
}))

vi.mock("../../src/runtime/shared/local-model", () => ({
  setLocalModelRuntimeConfig,
  loadLocalModel,
}))

type TestedModule = {
  meta: {
    configKey: string
  }
  setup: (
    options: LocalModelRuntimeConfig,
    nuxt: {
      options: {
        runtimeConfig: {
          public: Record<string, unknown>
        }
        nitro?: {
          publicAssets?: Array<{ baseURL: string; dir: string; maxAge?: number }>
        }
        vite?: {
          worker?: {
            format?: string
          }
        }
      }
      hook: (name: string, callback: () => Promise<void>) => void
    },
  ) => void
}

const testedModule = module as unknown as TestedModule

describe("module metadata", () => {
  beforeEach(() => {
    vi.clearAllMocks()
  })

  it("exposes the expected config key", () => {
    expect(testedModule.meta.configKey).toBe("localModel")
  })

  it("registers imports, plugins, redacted public config, and explicit startup warmup", async () => {
    let readyHook: (() => Promise<void>) | undefined
    type SetupNuxt = Parameters<typeof testedModule.setup>[1]
    const nuxt: SetupNuxt = {
      options: {
        runtimeConfig: {
          public: {},
        },
      },
      hook: vi.fn((name: string, callback: () => Promise<void>) => {
        if (name === "ready") {
          readyHook = callback
        }
      }),
    }

    const options = {
      runtime: "deno" as const,
      cacheDir: "./cache",
      allowRemoteModels: true,
      allowLocalModels: true,
      defaultTask: "feature-extraction" as const,
      serverPrewarm: ["embedding"],
      serverWorker: true,
      serverLimits: { maxLoadedModels: 2, maxConcurrency: 4 },
      browserWorker: true,
      browserPrewarm: ["embedding"],
      models: {
        embedding: {
          task: "feature-extraction" as const,
          model: "Xenova/all-MiniLM-L6-v2",
          options: {
            dtype: "q8" as const,
            cache_dir: "/srv/secret-cache",
            session_options: { intraOpNumThreads: 4 },
            token: "hf_secret_token",
          } as Record<string, unknown>,
        },
      },
      decisionModels: {
        triage: {
          source: "./models/triage",
          outputMap: { logits: "refund" },
          adapter: "~/decision-adapter",
          cache: true,
          cacheDir: "/srv/decision-cache",
          integrity: "sha256-abc123",
          sessionOptions: { apiKey: "secret" },
        },
      },
    }

    await testedModule.setup(options, nuxt)

    expect(setLocalModelRuntimeConfig).toHaveBeenCalledWith(
      expect.objectContaining({
        runtime: "deno",
        serverWorkerEntry: "/resolved./runtime/server/worker.js",
        decisionModels: {
          triage: expect.objectContaining({
            adapter: "/resolved~/decision-adapter",
          }),
        },
      }),
    )

    expect(addImports).toHaveBeenCalledWith({
      name: "useLocalModel",
      from: "/resolved./runtime/composables/useLocalModel",
    })
    expect(addImports).toHaveBeenCalledWith({
      name: "useDecisionModel",
      from: "/resolved./runtime/composables/useDecisionModel",
    })
    expect(addImports).toHaveBeenCalledWith({
      name: "prewarmLocalModel",
      from: "/resolved./runtime/composables/useLocalModel",
    })
    expect(addImports).toHaveBeenCalledWith({
      name: "useLocalModelStatus",
      from: "/resolved./runtime/composables/useLocalModelStatus",
    })
    expect(addTypeTemplate).toHaveBeenCalledWith(expect.objectContaining({
      filename: "types/nuxt-local-model-configured.d.ts",
    }))
    expect(addTypeTemplate).toHaveBeenCalledWith(expect.objectContaining({
      filename: "types/nuxt-local-model-decisions.d.ts",
    }))
    expect(addPlugin).toHaveBeenNthCalledWith(1, {
      src: "/resolved./runtime/plugins/hf-transformers.server",
      mode: "server",
    })
    expect(addPlugin).toHaveBeenNthCalledWith(2, {
      src: "/resolved./runtime/plugins/hf-transformers.client",
      mode: "client",
    })

    const publicConfig = (nuxt.options.runtimeConfig.public as { localModel?: Record<string, unknown> }).localModel
    expect(publicConfig).toMatchObject({
      allowRemoteModels: true,
      browserWorker: true,
      browserPrewarm: ["embedding"],
      models: {
        embedding: {
          task: "feature-extraction",
          model: "Xenova/all-MiniLM-L6-v2",
          options: { dtype: "q8" },
        },
      },
      decisionModels: {
        triage: {
          source: "./models/triage",
          outputMap: { logits: "refund" },
          cache: true,
          integrity: "sha256-abc123",
        },
      },
    })

    // Server-only topology, filesystem paths, and secrets must never reach clients.
    expect(publicConfig).not.toHaveProperty("serverWorkerEntry")
    expect(publicConfig).not.toHaveProperty("cacheDir")
    expect(publicConfig).not.toHaveProperty("runtime")
    expect(publicConfig).not.toHaveProperty("allowLocalModels")
    expect(publicConfig).not.toHaveProperty("serverPrewarm")
    expect(publicConfig).not.toHaveProperty("serverWorker")
    expect(publicConfig).not.toHaveProperty("serverLimits")
    const publicDecisionModels = publicConfig?.decisionModels as Record<string, Record<string, unknown>>
    expect(publicDecisionModels.triage).not.toHaveProperty("cacheDir")
    expect(publicDecisionModels.triage).not.toHaveProperty("sessionOptions")
    const publicModels = publicConfig?.models as Record<string, { options?: Record<string, unknown> }>
    expect(publicModels.embedding?.options).not.toHaveProperty("token")
    expect(publicModels.embedding?.options).not.toHaveProperty("cache_dir")
    expect(publicModels.embedding?.options).not.toHaveProperty("session_options")

    expect(nuxt.options.vite?.worker?.format).toBe("es")
    expect(addTypeTemplate.mock.calls[0]?.[0]?.getContents()).toContain("\"embedding\": \"feature-extraction\"")

    expect(readyHook).toBeTypeOf("function")
    await readyHook?.()
    expect(loadLocalModel).toHaveBeenCalledWith("embedding", options)
  })

  it("omits the client plugin when browserPrewarm has no targets", async () => {
    type SetupNuxt = Parameters<typeof testedModule.setup>[1]
    const nuxt: SetupNuxt = {
      options: {
        runtimeConfig: { public: {} },
      },
      hook: vi.fn(),
    }

    await testedModule.setup(
      {
        browserPrewarm: false,
        models: {
          embedding: {
            task: "feature-extraction",
            model: "Xenova/all-MiniLM-L6-v2",
          },
        },
      },
      nuxt,
    )

    expect(addPlugin).toHaveBeenCalledTimes(1)
    expect(addPlugin).toHaveBeenCalledWith({
      src: "/resolved./runtime/plugins/hf-transformers.server",
      mode: "server",
    })
  })

  it("supports disabling transformers or decision subsystems via features", async () => {
    type SetupNuxt = Parameters<typeof testedModule.setup>[1]
    const nuxt: SetupNuxt = {
      options: {
        runtimeConfig: { public: {} },
      },
      hook: vi.fn(),
    }

    await testedModule.setup(
      {
        features: { transformers: false, decision: true },
        decisionModels: {
          shared: { source: "my-org/my-decision-model", adapter: "shared-prefix" },
        },
      },
      nuxt,
    )

    expect(addPlugin).not.toHaveBeenCalled()
    expect(addTypeTemplate).toHaveBeenCalledTimes(1)
    expect(addTypeTemplate).toHaveBeenCalledWith(expect.objectContaining({
      filename: "types/nuxt-local-model-decisions.d.ts",
    }))
    expect(addTypeTemplate.mock.calls[0]?.[0]?.getContents()).toContain("\"shared\": true")
    expect(addImports).toHaveBeenCalledTimes(1)
    expect(addImports).toHaveBeenCalledWith({
      name: "useDecisionModel",
      from: "/resolved./runtime/composables/useDecisionModel",
    })
  })

  it("auto-mounts Nitro publicAssets for litert and gguf WASM directories when used", async () => {
    type SetupNuxt = Parameters<typeof testedModule.setup>[1]
    const nuxt: SetupNuxt = {
      options: {
        runtimeConfig: { public: {} },
      },
      hook: vi.fn(),
    }

    await testedModule.setup(
      {
        models: {
          vision: { engine: "litert", source: "/models/v.tflite" },
          chat: { engine: "gguf", source: "org/repo/m.gguf" },
        },
      },
      nuxt,
    )

    const baseURLs = (nuxt.options.nitro?.publicAssets ?? []).map(a => a.baseURL)
    expect(baseURLs).toContain("/_nuxt-local-model/litert-wasm")
    expect(baseURLs).toContain("/_nuxt-local-model/wllama-wasm")
  })

  it("publishes the bundled shared-prefix preset to the browser, stripping only path adapters", async () => {
    type SetupNuxt = Parameters<typeof testedModule.setup>[1]
    const fresh: SetupNuxt = {
      options: {
        runtimeConfig: {
          public: {},
        },
      },
      hook: vi.fn(),
    }
    await testedModule.setup(
      {
        decisionModels: {
          shared: { source: "my-org/my-decision-model", adapter: "shared-prefix" },
          custom: { source: "./models/x", adapter: "~/my-adapter" },
        },
      } as unknown as LocalModelRuntimeConfig,
      fresh,
    )
    const publicModels = (fresh.options.runtimeConfig.public as { localModel: { decisionModels: Record<string, { adapter?: string }> } }).localModel.decisionModels
    expect(publicModels.shared?.adapter).toBe("shared-prefix")
    expect(publicModels.custom).not.toHaveProperty("adapter")
  })

  it("does not warm models during startup unless serverPrewarm is configured", async () => {
    let readyHook: (() => Promise<void>) | undefined
    type SetupNuxt = Parameters<typeof testedModule.setup>[1]
    const nuxt: SetupNuxt = {
      options: {
        runtimeConfig: {
          public: {},
        },
      },
      hook: vi.fn((name: string, callback: () => Promise<void>) => {
        if (name === "ready") {
          readyHook = callback
        }
      }),
    }

    const options = {
      models: {
        embedding: {
          task: "feature-extraction" as const,
          model: "Xenova/all-MiniLM-L6-v2",
        },
      },
    }

    await testedModule.setup(options, nuxt)

    expect(readyHook).toBeTypeOf("function")
    await readyHook?.()
    expect(loadLocalModel).not.toHaveBeenCalled()
  })
})
