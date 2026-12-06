import { useRuntimeConfig } from "nuxt/app"
import type {
  LocalModelCallOptionsForName,
  LocalModelName,
  LocalModelResolvedModelForName,
  LocalModelRunner,
} from "../types"
import { type InternalLocalModelRuntimeConfig, resolveModelDefinition, resolveRuntimeConfig } from "../utils"

export { useLocalModelStatus } from "./useLocalModelStatus"

export async function useLocalModel<TName extends LocalModelName>(
  name: TName,
  callOptions: LocalModelCallOptionsForName<TName> = {} as LocalModelCallOptionsForName<TName>,
): Promise<LocalModelResolvedModelForName<TName>> {
  const publicRuntimeConfig = useRuntimeConfig().public as { localModel?: InternalLocalModelRuntimeConfig }
  const runtimeConfig = resolveRuntimeConfig(publicRuntimeConfig.localModel)
  const useBrowserWorker = runtimeConfig.browserWorker ?? false
  const definition = resolveModelDefinition(name, runtimeConfig)
  const engine = definition.engine ?? "transformers"

  // Inline `import.meta.server` / `import.meta.client` so Vite/Rolldown statically
  // dead-code-eliminates the server loader from browser bundles (and vice versa)
  // while falling back to `process.server` / `process.client` in Node unit tests.
  if (import.meta.server || (!import.meta.client && Boolean((process as { server?: boolean }).server))) {
    const { getLocalModel } = await import("../shared/local-model")
    return getLocalModel(name, callOptions) as Promise<LocalModelResolvedModelForName<TName>>
  }

  if (engine === "litert") {
    const { createLiteRtRunner } = await import("../engines/litert")
    return createLiteRtRunner(
      {
        name,
        source: definition.source || definition.model,
        accelerator: definition.accelerator,
        wasmPath: definition.wasmPath,
        engineOptions: definition.engineOptions,
      },
      callOptions as Record<string, unknown>,
    ) as Promise<LocalModelResolvedModelForName<TName>>
  }

  if (engine === "gguf") {
    const { createGgufRunner } = await import("../engines/gguf")
    return createGgufRunner(
      {
        name,
        source: definition.source || definition.model,
        cacheDir: runtimeConfig.cacheDir,
        wasmPath: definition.wasmPath,
        engineOptions: definition.engineOptions,
      },
      callOptions as Record<string, unknown>,
    ) as Promise<LocalModelResolvedModelForName<TName>>
  }

  if (engine === "browser-ai") {
    const { createBrowserAiRunner } = await import("../engines/browser-ai")
    return createBrowserAiRunner(
      {
        name,
        fallback: definition.fallback,
        engineOptions: definition.engineOptions,
        loadFallback: async alias =>
          (await useLocalModel(alias as LocalModelName, callOptions)) as unknown as LocalModelRunner,
      },
      callOptions as Record<string, unknown>,
    ) as Promise<LocalModelResolvedModelForName<TName>>
  }

  const pipelineOptions = definition.options || {}

  if ((import.meta.client || (!import.meta.server && Boolean((process as { client?: boolean }).client))) && useBrowserWorker) {
    const key = [name, definition.task, definition.model, runtimeConfig.cacheDir].join("::")
    const { getOrCreateBrowserWorkerRunner } = await import("./browser-worker-runner")
    const runner = await getOrCreateBrowserWorkerRunner(
      key,
      name,
      definition.task,
      definition.model,
      pipelineOptions,
      runtimeConfig.cacheDir,
      runtimeConfig,
    )

    return Object.assign(
      async (...args: unknown[]) => {
        const runtimeCallOptions = {
          ...callOptions,
          ...(args[1] as Record<string, unknown> | undefined),
        }
        return runner(args[0], runtimeCallOptions)
      },
      {
        stream: runner.stream
          ? (input: unknown, streamOptions?: Record<string, unknown>) =>
              runner.stream!(input, {
                ...callOptions,
                ...streamOptions,
              })
          : undefined,
        dispose: runner.dispose ? async () => runner.dispose?.() : undefined,
      },
    ) as LocalModelResolvedModelForName<TName>
  }

  const { loadBrowserLocalModel } = await import("../shared/browser-local-model")
  return loadBrowserLocalModel(name, runtimeConfig, callOptions) as Promise<LocalModelResolvedModelForName<TName>>
}

export async function prewarmLocalModel<TName extends LocalModelName>(
  name: TName,
  callOptions: LocalModelCallOptionsForName<TName> = {} as LocalModelCallOptionsForName<TName>,
) {
  return useLocalModel(name, callOptions)
}
