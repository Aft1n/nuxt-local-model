import { defineNuxtPlugin, useRuntimeConfig } from "nuxt/app"
import { type InternalLocalModelRuntimeConfig, resolvePrewarmTargets, resolveRuntimeConfig } from "../utils"

/**
 * Only registered by the module when `browserPrewarm` has valid model targets.
 * Intentionally does NOT import `@huggingface/transformers` during plugin setup
 * so initial hydration stays completely unblocked; environment setup happens
 * lazily inside `prewarmLocalModel` on idle after `app:mounted`.
 */
export default defineNuxtPlugin((nuxtApp) => {
  const runtimeConfig = useRuntimeConfig()
  const publicRuntimeConfig = runtimeConfig.public as { localModel?: InternalLocalModelRuntimeConfig }
  const localModel = resolveRuntimeConfig(publicRuntimeConfig.localModel)

  const targets = resolvePrewarmTargets(localModel.browserPrewarm, localModel.models)
    .filter(name => name in (localModel.models || {}))

  if (!targets.length) return

  nuxtApp.hook("app:mounted", () => {
    const schedule = typeof window !== "undefined" && "requestIdleCallback" in window
      ? (callback: () => void) => (window as Window & { requestIdleCallback: (cb: () => void, options?: { timeout: number }) => number })
          .requestIdleCallback(callback, { timeout: 1500 })
      : (callback: () => void) => window.setTimeout(callback, 0)

    schedule(() => {
      void import("../composables/useLocalModel").then(async ({ prewarmLocalModel }) => {
        const results = await Promise.allSettled(targets.map(name => prewarmLocalModel(name)))
        results.forEach((result, index) => {
          if (result.status === "rejected") {
            const reason = result.reason instanceof Error ? result.reason.message : String(result.reason)
            console.warn(`[nuxt-local-model] failed to browser-prewarm model "${targets[index]}": ${reason}`)
          }
        })
      })
    })
  })
})
