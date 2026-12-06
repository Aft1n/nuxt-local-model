import { useRuntimeConfig } from "nuxt/app"
import type {
  DecisionDecideOptions,
  DecisionModelLoadOptions,
  DecisionModelName,
  DecisionQuestionMap,
  DecisionRequest,
  DecisionResult,
} from "../types"
import { resolveDecisionModelDefinition } from "../utils"
import { createDecisionAdapter, type DecisionAdapterFactory } from "../shared/decision-adapter"
import {
  decisionSessionKey,
  getDecisionSession,
  releaseDecisionSession,
  reloadDecisionSession,
  resetDecisionSessions,
} from "../shared/decision-session"

interface DecisionRuntimeConfig {
  cacheDir?: string
  decisionModels?: Record<string, DecisionModelLoadOptions>
}

export { resetDecisionSessions as resetDecisionModelCache }

export type DecisionModelAdapterFactory = DecisionAdapterFactory

export interface UseDecisionModelOptions {
  /** Override the configured adapter factory for this call. */
  adapter?: DecisionModelAdapterFactory
  /** Override the configured model source for this call. */
  source?: string
  /** Bypass the session cache and load a fresh adapter. */
  reload?: boolean
}

export interface DecisionModel<TOptions extends DecisionDecideOptions = DecisionDecideOptions> {
  /** The resolved definition this instance was created from. */
  readonly definition: DecisionModelLoadOptions
  /** Evaluate typed questions against a state and return narrowed answers. */
  decide<const TQuestions extends DecisionQuestionMap>(
    request: DecisionRequest<TQuestions>,
    options?: TOptions,
  ): Promise<DecisionResult<TQuestions>>
  /** Release the underlying session. */
  dispose(): Promise<void>
}

function isServerRuntime() {
  if (typeof import.meta.server === "boolean") return import.meta.server
  return typeof window === "undefined"
}

/**
 * Load a decision model registered under `localModel.decisionModels` in
 * `nuxt.config` and return a judge for it.
 */
export async function useDecisionModel<TName extends DecisionModelName = DecisionModelName>(
  name: TName,
  options: UseDecisionModelOptions = {},
): Promise<DecisionModel> {
  const runtime = useRuntimeConfig() as {
    localModel?: DecisionRuntimeConfig
    public?: { localModel?: DecisionRuntimeConfig }
  }
  const sourceConfig = isServerRuntime()
    ? (runtime.localModel ?? runtime.public?.localModel)
    : runtime.public?.localModel

  const baseDefinition = resolveDecisionModelDefinition(
    name,
    sourceConfig,
    options.source ? { source: options.source } : undefined,
  )
  const definition: DecisionModelLoadOptions = baseDefinition.cache && !baseDefinition.cacheDir && sourceConfig?.cacheDir
    ? { ...baseDefinition, cacheDir: sourceConfig.cacheDir }
    : baseDefinition

  const key = decisionSessionKey(name, definition, options.adapter)
  const load = () => createDecisionAdapter(definition, options.adapter, {
    allowCustomSpecifier: isServerRuntime(),
  })
  const session = options.reload
    ? reloadDecisionSession(key, load)
    : getDecisionSession(key, load)
  const adapter = await session

  let disposed = false
  return {
    definition,
    decide: (request, decideOptions) => adapter.decide(request, decideOptions),
    dispose: async () => {
      if (disposed) return
      disposed = true
      if (releaseDecisionSession(key, session)) {
        await adapter.dispose?.()
      }
    },
  }
}
