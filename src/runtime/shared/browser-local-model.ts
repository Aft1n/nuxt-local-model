import type {
  LocalModelPipeline,
  LocalModelPipelineOptions,
  LocalModelRuntimeConfig,
  LocalModelStreamOptions,
} from "../types"
import {
  applyLocalModelEnvironment,
  resolveModelDefinition,
  resolveRuntimeConfig,
} from "../utils"
import {
  createTransformersProgressHandler,
  negotiateBrowserExecution,
  updateModelStatus,
} from "./model-status"
import { runPipelineStream } from "./stream-helper"

/**
 * Browser-only main-thread model loader. Kept completely separate from
 * `local-model.ts` so Vite never bundles `node:fs`, `node:worker_threads`,
 * `onnxruntime-node`, or server worker orchestration into client chunks.
 */

const browserModelCache = new Map<string, Promise<LocalModelPipeline>>()
const browserModelRefs = new Map<Promise<LocalModelPipeline>, number>()

function cacheKey(name: string, task: string, model: string) {
  return [name, task, model].join("::")
}

async function createBrowserPipeline(
  name: string,
  task: string,
  model: string,
  options: Record<string, unknown>,
) {
  updateModelStatus(name, {
    status: "probing",
    progress: 0,
    error: undefined,
  })

  const negotiated = await negotiateBrowserExecution(options)
  updateModelStatus(name, {
    status: "downloading",
    device: negotiated.device,
    dtype: negotiated.dtype,
  })

  const progressHandler = createTransformersProgressHandler(name)
  const existingCallback = typeof negotiated.options.progress_callback === "function"
    ? (negotiated.options.progress_callback as (event: unknown) => void)
    : undefined

  const { pipeline } = await import("@huggingface/transformers")
  const pipelineFactory = pipeline as unknown as (
    task: string,
    model: string,
    options?: Record<string, unknown>,
  ) => Promise<LocalModelPipeline>

  const loaded = await pipelineFactory(task, model, {
    ...negotiated.options,
    progress_callback: (event: Parameters<typeof progressHandler>[0]) => {
      progressHandler(event)
      existingCallback?.(event)
    },
  })

  updateModelStatus(name, {
    status: "ready",
    progress: 100,
    device: negotiated.device,
    dtype: negotiated.dtype,
    error: undefined,
  })

  return loaded
}

export async function loadBrowserLocalModel(
  name: string,
  runtimeConfig: LocalModelRuntimeConfig,
  callOptions: LocalModelPipelineOptions = {},
): Promise<LocalModelPipeline> {
  const resolvedConfig = resolveRuntimeConfig(runtimeConfig)
  const definition = resolveModelDefinition(name, resolvedConfig)

  await applyLocalModelEnvironment({
    cacheDir: resolvedConfig.cacheDir,
    allowRemoteModels: resolvedConfig.allowRemoteModels,
    allowLocalModels: false,
  })

  const key = cacheKey(name, definition.task, definition.model)
  let pending = browserModelCache.get(key)

  if (!pending) {
    pending = createBrowserPipeline(name, definition.task, definition.model, definition.options || {}).catch((error) => {
      if (browserModelCache.get(key) === pending) {
        browserModelCache.delete(key)
      }
      browserModelRefs.delete(pending!)
      updateModelStatus(name, {
        status: "error",
        error: error instanceof Error ? error : new Error(String(error)),
      })
      throw error
    })
    browserModelCache.set(key, pending)
    browserModelRefs.set(pending, 1)
  } else {
    browserModelRefs.set(pending, (browserModelRefs.get(pending) ?? 0) + 1)
  }

  const handle = pending
  const loaded = await handle
  let disposed = false

  return Object.assign(
    async (...args: unknown[]) => {
      const input = args[0]
      const runtimeCallOptions = args[1] as Record<string, unknown> | undefined
      return loaded(input, {
        ...(callOptions as Record<string, unknown>),
        ...runtimeCallOptions,
      })
    },
    {
      stream: (input: unknown, streamOptions?: LocalModelStreamOptions) =>
        runPipelineStream(loaded, input, {
          ...(callOptions as Record<string, unknown>),
          ...streamOptions,
        }),
      dispose: async () => {
        if (disposed) return
        disposed = true
        const holders = browserModelRefs.get(handle)
        if (holders === undefined) return
        if (holders > 1) {
          browserModelRefs.set(handle, holders - 1)
          return
        }
        browserModelRefs.delete(handle)
        if (browserModelCache.get(key) === handle) {
          browserModelCache.delete(key)
        }
        await loaded.dispose?.()
      },
    },
  ) as LocalModelPipeline
}
