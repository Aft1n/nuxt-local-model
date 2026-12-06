import { defineNuxtPlugin, useRuntimeConfig } from "nuxt/app"
import { readdir, stat } from "node:fs/promises"
import { setLocalModelRuntimeConfig } from "../shared/local-model"
import { type InternalLocalModelRuntimeConfig, resolveRuntimeConfig } from "../utils"

async function countCachedEntries(cacheDir: string) {
  try {
    const entries = await readdir(cacheDir, { withFileTypes: true })
    return entries.filter((entry) => entry.isDirectory() || entry.isFile()).length
  } catch {
    return 0
  }
}

export default defineNuxtPlugin(async () => {
  const runtimeConfig = useRuntimeConfig() as {
    localModel?: InternalLocalModelRuntimeConfig
    public?: { localModel?: InternalLocalModelRuntimeConfig }
  }
  // Prefer the unredacted private runtime config so SSR startup never
  // overwrites server-only fields (worker entry, custom adapters, credentials)
  // with the redacted public copy.
  const sourceConfig = runtimeConfig.localModel ?? runtimeConfig.public?.localModel
  const localModel = resolveRuntimeConfig(sourceConfig)

  setLocalModelRuntimeConfig(localModel)

  if (!localModel.debug) return

  const modelNames = Object.keys(localModel.models || {})
  const cacheStat = await stat(localModel.cacheDir).catch(() => null)
  const cachedEntries = cacheStat?.isDirectory() ? await countCachedEntries(localModel.cacheDir) : 0
  const cacheStatus = cachedEntries > 0
    ? `found ${cachedEntries} cached entr${cachedEntries === 1 ? "y" : "ies"} at ${localModel.cacheDir}`
    : `no cached models yet at ${localModel.cacheDir}`

  console.debug(
    `[nuxt-local-model] ${cacheStatus}; ${modelNames.length} model(s) configured (serverPrewarm=${JSON.stringify(localModel.serverPrewarm)})`,
  )
})
