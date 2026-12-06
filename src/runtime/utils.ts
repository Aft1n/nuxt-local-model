import type {
  DecisionModelRegistry,
  DecisionModelLoadOptions,
  LocalModelDefinition,
  LocalModelModelRegistry,
  LocalModelPipelineLoadOptions,
  LocalModelRuntime,
  LocalModelRuntimeConfig,
  LocalModelServerLimits,
  LocalModelSupportedRuntime,
} from "./types"

export interface InternalLocalModelRuntimeConfig extends LocalModelRuntimeConfig {
  serverWorkerEntry?: string
}

export interface ResolvedLocalModelRuntimeConfig extends Omit<InternalLocalModelRuntimeConfig, "runtime" | "models" | "decisionModels"> {
  runtime: LocalModelSupportedRuntime
  models: LocalModelModelRegistry
  decisionModels: DecisionModelRegistry
  cacheDir: string
  allowRemoteModels: boolean
  allowLocalModels: boolean
  serverPrewarm: boolean | string[]
  browserPrewarm: boolean | string[]
  serverLimits?: LocalModelServerLimits
  debug: boolean
}

function readEnvValue(name: string) {
  const processValue = (globalThis as { process?: { env?: Record<string, string | undefined> } }).process?.env?.[name]
  if (typeof processValue === "string" && processValue.trim()) {
    return processValue.trim()
  }

  const deno = globalThis as { Deno?: { env?: { get?: (key: string) => string | undefined } } }
  try {
    const denoValue = deno.Deno?.env?.get?.(name)
    if (typeof denoValue === "string" && denoValue.trim()) {
      return denoValue.trim()
    }
  } catch {
    // Deno.env can throw when env access is not allowed.
  }

  return undefined
}

export function detectLocalModelRuntime(runtime: LocalModelRuntime = "auto"): LocalModelSupportedRuntime {
  if (runtime !== "auto") {
    return runtime
  }

  const bun = globalThis as { Bun?: unknown; process?: { versions?: { bun?: string } } }
  if (bun.Bun || bun.process?.versions?.bun) {
    return "bun"
  }

  const deno = globalThis as { Deno?: { version?: { deno?: string } } }
  if (deno.Deno?.version?.deno) {
    return "deno"
  }

  return "node"
}

export function resolveCacheDir(cacheDir?: string) {
  if (cacheDir?.trim()) return cacheDir.trim()
  return readEnvValue("NUXT_LOCAL_MODEL_CACHE_DIR") || "./.ai-models"
}

export function resolvePrewarmTargets(prewarm: boolean | string[], models: Record<string, unknown>): string[] {
  if (prewarm === true) return Object.keys(models)
  if (Array.isArray(prewarm)) return prewarm
  return []
}

export function resolveRuntimeConfig(config?: InternalLocalModelRuntimeConfig): ResolvedLocalModelRuntimeConfig {
  return {
    runtime: detectLocalModelRuntime(config?.runtime ?? "auto"),
    allowRemoteModels: config?.allowRemoteModels ?? true,
    allowLocalModels: config?.allowLocalModels ?? true,
    cacheDir: resolveCacheDir(config?.cacheDir),
    defaultTask: config?.defaultTask ?? "feature-extraction",
    serverPrewarm: config?.serverPrewarm ?? false,
    serverWorker: config?.serverWorker ?? false,
    serverWorkerEntry: config?.serverWorkerEntry,
    serverLimits: config?.serverLimits,
    browserWorker: config?.browserWorker ?? false,
    browserPrewarm: config?.browserPrewarm ?? false,
    debug: config?.debug ?? false,
    features: config?.features,
    models: config?.models ?? {},
    decisionModels: config?.decisionModels ?? {},
  }
}

export async function applyLocalModelEnvironment(
  config: Pick<ResolvedLocalModelRuntimeConfig, "cacheDir" | "allowRemoteModels" | "allowLocalModels">,
) {
  const { env } = await import("@huggingface/transformers")
  if (typeof window === "undefined") {
    env.cacheDir = resolveCacheDir(config.cacheDir)
    env.localModelPath = env.cacheDir
    env.allowLocalModels = config.allowLocalModels
  } else {
    env.allowLocalModels = false
  }
  env.allowRemoteModels = config.allowRemoteModels
}

export function canUseServerWorkerForRuntime(runtime: LocalModelSupportedRuntime) {
  return runtime === "node" || runtime === "bun" || runtime === "deno"
}

export function resolveModelDefinition(
  name: string,
  runtimeConfig: InternalLocalModelRuntimeConfig | undefined,
  loadOptions?: LocalModelPipelineLoadOptions,
): LocalModelDefinition & { task: string; model: string } {
  const resolved = resolveRuntimeConfig(runtimeConfig)
  const registryEntry = resolved.models?.[name]

  if (!registryEntry) {
    throw new Error(`Local model "${name}" is not defined in nuxt.config.`)
  }

  return {
    ...registryEntry,
    engine: registryEntry.engine ?? "transformers",
    task: registryEntry.task || resolved.defaultTask || "feature-extraction",
    model: registryEntry.model || registryEntry.source || name,
    options: {
      ...registryEntry.options,
      ...loadOptions,
    },
  }
}

export function resolveDecisionModelDefinition(
  name: string,
  runtimeConfig: InternalLocalModelRuntimeConfig | undefined,
  overrides?: Partial<DecisionModelLoadOptions>,
): DecisionModelLoadOptions {
  const registryEntry = runtimeConfig?.decisionModels?.[name]

  if (!registryEntry) {
    throw new Error(`Decision model "${name}" is not defined in nuxt.config.`)
  }

  if (!registryEntry.source || typeof registryEntry.source !== "string" || !registryEntry.source.trim()) {
    throw new Error(`Decision model "${name}" must declare a non-empty "source" in nuxt.config.`)
  }

  return {
    ...registryEntry,
    ...overrides,
    source: overrides?.source || registryEntry.source,
  }
}
