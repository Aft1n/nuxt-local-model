import type {} from "./runtime/nuxt"
import { defineNuxtModule, addImports, addPlugin, addServerPlugin, addTypeTemplate, createResolver, resolvePath } from "@nuxt/kit"
import { existsSync } from "node:fs"
import { createRequire } from "node:module"
import { dirname, join } from "node:path"
// `@nuxt/schema` must be a direct dependency: pnpm's isolated node_modules does
// not expose transitive packages to the root project.
import type { Nuxt, NuxtModule } from "@nuxt/schema"
import type { LocalModelModelRegistry, LocalModelRuntimeConfig } from "./runtime/types"
import { type InternalLocalModelRuntimeConfig, resolvePrewarmTargets } from "./runtime/utils"
import { setLocalModelRuntimeConfig } from "./runtime/shared/local-model"

type LocalModelPublicRuntimeConfig = Pick<
  LocalModelRuntimeConfig,
  "allowRemoteModels" | "defaultTask" | "browserWorker" | "browserPrewarm" | "debug" | "models" | "decisionModels"
>

export type NuxtLlmModuleOptions = LocalModelRuntimeConfig

/**
 * Sensitive or server-only fields inside `models.*.options` / `engineOptions`
 * that must never be serialized into `runtimeConfig.public`.
 */
const REDACTED_MODEL_OPTION_KEYS = new Set([
  "token",
  "headers",
  "cache_dir",
  "local_files_only",
  "session_options",
])

function sanitizeOptionsRecord(record: Record<string, unknown> | undefined) {
  if (!record) return undefined
  const entries = Object.entries(record).filter(([key]) => !REDACTED_MODEL_OPTION_KEYS.has(key))
  return entries.length > 0 ? Object.fromEntries(entries) : undefined
}

/**
 * Strip credentials and server-only filesystem/session fields from model load
 * options before exposing `models` to `runtimeConfig.public`.
 */
function toPublicModels(models: LocalModelModelRegistry | undefined): LocalModelModelRegistry | undefined {
  if (!models) return models

  return Object.fromEntries(
    Object.entries(models).map(([alias, definition]) => {
      if (!definition) return [alias, definition]
      const { options, engineOptions, ...rest } = definition
      const sanitizedOptions = sanitizeOptionsRecord(options as Record<string, unknown> | undefined)
      const sanitizedEngineOptions = sanitizeOptionsRecord(engineOptions)
      return [
        alias,
        {
          ...rest,
          ...(sanitizedOptions ? { options: sanitizedOptions } : {}),
          ...(sanitizedEngineOptions ? { engineOptions: sanitizedEngineOptions } : {}),
        },
      ]
    }),
  )
}

/**
 * `runtimeConfig.public` is serialized to every client, so it must not carry
 * server-only detail (`adapter`, `sessionOptions`, `fetch`, `cacheDir`).
 */
function toPublicDecisionModels(
  decisionModels: LocalModelRuntimeConfig["decisionModels"],
): LocalModelRuntimeConfig["decisionModels"] {
  if (!decisionModels) return decisionModels

  return Object.fromEntries(
    Object.entries(decisionModels).map(([alias, definition]) => {
      const { adapter, sessionOptions: _sessionOptions, fetch: _fetch, cacheDir: _cacheDir, ...rest } = definition
      const preset = adapter?.toLowerCase() === "shared-prefix"
        ? { adapter }
        : {}
      return [alias, { ...rest, ...preset }]
    }),
  )
}

function renderLocalModelRegistry(options: LocalModelRuntimeConfig) {
  const defaultTask = options.defaultTask || "feature-extraction"
  const entries = Object.entries(options.models || {})
    .sort(([left], [right]) => left.localeCompare(right))
    .map(([alias, definition]) => {
      const task = definition?.task || defaultTask
      return `    ${JSON.stringify(alias)}: ${JSON.stringify(task)}`
    })

  const body = entries.length > 0 ? `\n${entries.join("\n")}\n` : "\n"

  return `declare global {
  interface NuxtLocalModelRegistry {${body}  }
}

export {}
`
}

function renderDecisionModelRegistry(options: LocalModelRuntimeConfig) {
  const entries = Object.keys(options.decisionModels || {})
    .sort((left, right) => left.localeCompare(right))
    .map(alias => `    ${JSON.stringify(alias)}: true`)

  const body = entries.length > 0 ? `\n${entries.join("\n")}\n` : "\n"

  return `declare global {
  interface NuxtDecisionModelRegistry {${body}  }
}

export {}
`
}

const ALIAS_PREFIXES = ["~/", "@/", "/"] as const

async function resolveDecisionModelAdapters(
  decisionModels: LocalModelRuntimeConfig["decisionModels"],
  resolveAlias: (path: string) => string | Promise<string>,
): Promise<LocalModelRuntimeConfig["decisionModels"]> {
  if (!decisionModels) return decisionModels

  const entries = await Promise.all(
    Object.entries(decisionModels).map(async ([alias, definition]) => {
      const specifier = definition.adapter
      const needsResolving = specifier && ALIAS_PREFIXES.some(prefix => specifier.startsWith(prefix))
      return [
        alias,
        needsResolving ? { ...definition, adapter: await resolveAlias(specifier) } : definition,
      ] as const
    }),
  )
  return Object.fromEntries(entries)
}

/**
 * Automatically mount optional WASM asset directories (`@litertjs/core/wasm` or
 * `@wllama/wllama/esm/wasm`) into Nitro `publicAssets` when an app configures
 * a model using that engine.
 */
function tryMountWasmPublicAsset(
  nuxt: Nuxt,
  pkgName: string,
  subDir: string,
  baseURL: string,
) {
  try {
    const req = createRequire(import.meta.url)
    const pkgJsonPath = req.resolve(`${pkgName}/package.json`)
    const assetDir = join(dirname(pkgJsonPath), subDir)
    if (!existsSync(assetDir)) return

    nuxt.options.nitro ||= {}
    const nitroOptions = nuxt.options.nitro as {
      publicAssets?: Array<{ baseURL?: string; dir: string; maxAge?: number }>
    }
    nitroOptions.publicAssets ||= []
    const alreadyMounted = nitroOptions.publicAssets.some(
      asset => asset.baseURL === baseURL,
    )
    if (!alreadyMounted) {
      nitroOptions.publicAssets.push({
        baseURL,
        dir: assetDir,
        maxAge: 60 * 60 * 24 * 30,
      })
    }
  } catch {
    // Optional peer dependency is not installed; runtime error handles missing peer.
  }
}

const module: NuxtModule<NuxtLlmModuleOptions, NuxtLlmModuleOptions, false> = defineNuxtModule<NuxtLlmModuleOptions>({
  meta: {
    name: "nuxt-local-model",
    configKey: "localModel",
    compatibility: { nuxt: ">=4.0.0" },
  },
  defaults: {
    runtime: "auto",
    cacheDir: "./.ai-models",
    allowRemoteModels: true,
    allowLocalModels: true,
    defaultTask: "feature-extraction",
    serverPrewarm: false,
    serverWorker: false,
    browserWorker: false,
    browserPrewarm: false,
    debug: false,
    features: {
      transformers: true,
      decision: true,
    },
    models: {},
    decisionModels: {},
  },
  async setup(options, nuxt) {
    const { resolve } = createResolver(import.meta.url)
    const transformersEnabled = options.features?.transformers !== false
    const decisionEnabled = options.features?.decision !== false

    const workerCandidates = [
      resolve("./runtime/server/worker.js"),
      resolve("../dist/runtime/server/worker.js"),
    ]
    const serverWorkerEntry = workerCandidates.find(path => existsSync(path))
    const decisionModels = decisionEnabled
      ? await resolveDecisionModelAdapters(
          options.decisionModels,
          path => resolvePath(path, { alias: nuxt.options.alias }),
        )
      : {}

    if (transformersEnabled && options.browserWorker) {
      nuxt.options.vite ||= {}
      nuxt.options.vite.worker ||= {}
      nuxt.options.vite.worker.format ||= "es"
    }

    if (transformersEnabled && options.models) {
      const configuredModels = Object.values(options.models)
      if (configuredModels.some(entry => entry?.engine === "litert")) {
        tryMountWasmPublicAsset(nuxt, "@litertjs/core", "wasm", "/_nuxt-local-model/litert-wasm")
      }
      if (configuredModels.some(entry => entry?.engine === "gguf")) {
        tryMountWasmPublicAsset(nuxt, "@wllama/wllama", "esm/wasm", "/_nuxt-local-model/wllama-wasm")
      }
    }

    setLocalModelRuntimeConfig({
      ...options,
      decisionModels,
      serverWorkerEntry,
    })

    const privateRuntimeConfig = nuxt.options.runtimeConfig as unknown as {
      localModel?: InternalLocalModelRuntimeConfig
    }
    privateRuntimeConfig.localModel = {
      ...options,
      decisionModels: decisionModels ?? {},
      serverWorkerEntry: serverWorkerEntry ?? "",
    }

    const publicRuntimeConfig = nuxt.options.runtimeConfig.public as Record<string, unknown> & {
      localModel?: LocalModelPublicRuntimeConfig
    }
    publicRuntimeConfig.localModel = {
      allowRemoteModels: options.allowRemoteModels,
      defaultTask: options.defaultTask,
      browserWorker: options.browserWorker,
      browserPrewarm: options.browserPrewarm,
      debug: options.debug,
      models: transformersEnabled ? toPublicModels(options.models) : {},
      decisionModels: decisionEnabled ? toPublicDecisionModels(decisionModels) : {},
    }

    if (transformersEnabled || decisionEnabled) {
      addServerPlugin(resolve("./runtime/server/config-plugin"))
    }

    if (transformersEnabled) {
      addImports({
        name: "useLocalModel",
        from: resolve("./runtime/composables/useLocalModel"),
      })

      addImports({
        name: "prewarmLocalModel",
        from: resolve("./runtime/composables/useLocalModel"),
      })

      addImports({
        name: "useLocalModelStatus",
        from: resolve("./runtime/composables/useLocalModelStatus"),
      })

      addTypeTemplate({
        filename: "types/nuxt-local-model-configured.d.ts",
        getContents: () => renderLocalModelRegistry(options),
      })

      addPlugin({
        src: resolve("./runtime/plugins/hf-transformers.server"),
        mode: "server",
      })

      const browserPrewarmTargets = resolvePrewarmTargets(options.browserPrewarm ?? false, options.models || {})
        .filter(name => name in (options.models || {}))
      if (browserPrewarmTargets.length > 0) {
        addPlugin({
          src: resolve("./runtime/plugins/hf-transformers.client"),
          mode: "client",
        })
      }

      nuxt.hook("ready", async () => {
        const modelNames = resolvePrewarmTargets(options.serverPrewarm ?? false, options.models || {})
          .filter(name => name in (options.models || {}))
        if (modelNames.length === 0) return
        const { loadLocalModel } = await import("./runtime/shared/local-model")
        const results = await Promise.allSettled(modelNames.map((name) => loadLocalModel(name, options)))
        results.forEach((result, index) => {
          if (result.status === "rejected") {
            const name = modelNames[index]
            const reason = result.reason instanceof Error ? result.reason.message : String(result.reason)
            console.warn(`[nuxt-local-model] failed to warm model "${name}" during startup: ${reason}`)
          }
        })
      })
    }

    if (decisionEnabled) {
      addImports({
        name: "useDecisionModel",
        from: resolve("./runtime/composables/useDecisionModel"),
      })

      addTypeTemplate({
        filename: "types/nuxt-local-model-decisions.d.ts",
        getContents: () => renderDecisionModelRegistry(options),
      })
    }
  },
})

export default module
