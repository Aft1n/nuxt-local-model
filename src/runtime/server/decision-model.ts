import type {
  DecisionDecideOptions,
  DecisionModelLoadOptions,
  DecisionModelName,
  DecisionQuestionMap,
  DecisionRequest,
  DecisionResult,
} from "../types"
import { type InternalLocalModelRuntimeConfig, resolveDecisionModelDefinition } from "../utils"
import { createDecisionAdapter, type DecisionAdapterFactory } from "../shared/decision-adapter"
import {
  decisionSessionKey,
  getDecisionSession,
  releaseDecisionSession,
  resetDecisionSessions,
} from "../shared/decision-session"

const runtimeConfigSymbol = Symbol.for("nuxt-local-model:runtime-config")

export { resetDecisionSessions as resetDecisionModelCache }

export interface ServerDecisionModel {
  readonly definition: DecisionModelLoadOptions
  decide<const TQuestions extends DecisionQuestionMap>(
    request: DecisionRequest<TQuestions>,
    options?: DecisionDecideOptions,
  ): Promise<DecisionResult<TQuestions>>
  dispose(): Promise<void>
}

export type ServerDecisionAdapterFactory = DecisionAdapterFactory

/**
 * Server-side entry point for decision models.
 */
export async function getDecisionModel<TName extends DecisionModelName = DecisionModelName>(
  name: TName,
  overrides: {
    source?: string
    adapter?: ServerDecisionAdapterFactory
    /**
     * Explicit resolved config override. Normally the module's Nitro plugin
     * populates the server-side store from private runtime config.
     */
    config?: InternalLocalModelRuntimeConfig
  } = {},
): Promise<ServerDecisionModel> {
  const stored = overrides.config
    ?? ((globalThis as Record<PropertyKey, unknown>)[runtimeConfigSymbol] as InternalLocalModelRuntimeConfig | undefined)
  const baseDefinition = resolveDecisionModelDefinition(
    name,
    stored,
    overrides.source ? { source: overrides.source } : undefined,
  )
  const definition: DecisionModelLoadOptions = baseDefinition.cache && !baseDefinition.cacheDir && stored?.cacheDir
    ? { ...baseDefinition, cacheDir: stored.cacheDir }
    : baseDefinition

  const key = decisionSessionKey(name, definition, overrides.adapter)

  const session = getDecisionSession(key, () =>
    createDecisionAdapter(definition, overrides.adapter, { allowCustomSpecifier: true }),
  )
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
