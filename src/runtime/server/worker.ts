import { isMainThread, parentPort, threadId, workerData } from "node:worker_threads"
import type { LocalModelPipeline, LocalModelStreamOptions, LocalModelTask, LocalModelTransferMode } from "../types"
import { serializeWorkerResult, serializeWorkerTransferable } from "../shared/serialize"
import { runPipelineStream } from "../shared/stream-helper"
import { applyLocalModelEnvironment } from "../utils"

const { id, task, model, options, cacheDir, allowRemoteModels, allowLocalModels, debug } = workerData as {
  id: string
  task: LocalModelTask
  model: string
  options?: Record<string, unknown>
  cacheDir?: string
  allowRemoteModels?: boolean
  allowLocalModels?: boolean
  debug?: boolean
}

const activeStreams = new Map<string, AbortController>()

const modelPromise = (async () => {
  await applyLocalModelEnvironment({
    cacheDir: cacheDir || "./.ai-models",
    allowRemoteModels: allowRemoteModels ?? true,
    allowLocalModels: allowLocalModels ?? true,
  })

  if (debug) {
    console.debug(
      `[nuxt-local-model] server worker ready threadId=${threadId} mainThread=${isMainThread} cacheDir=${cacheDir || "./.ai-models"}`,
    )
  }

  const { pipeline } = await import("@huggingface/transformers")
  const pipelineFactory = pipeline as unknown as (
    task: LocalModelTask,
    model: string,
    options?: Record<string, unknown>,
  ) => Promise<LocalModelPipeline>
  return pipelineFactory(task, model, options || {})
})()

type ServerWorkerInputMessage =
  | { type: "run"; requestId: string; args: unknown[]; transfer?: LocalModelTransferMode }
  | { type: "stream"; requestId: string; args: unknown[] }
  | { type: "stream-abort"; requestId: string }
  | { type: "dispose" }

parentPort?.on("message", async (message: ServerWorkerInputMessage) => {
  try {
    if (message.type === "dispose") {
      for (const [reqId, controller] of activeStreams) {
        controller.abort()
        activeStreams.delete(reqId)
      }
      await modelPromise.then(
        runner => Promise.resolve(runner.dispose?.()).catch(() => {}),
        () => {},
      )
      parentPort?.postMessage({ id, ok: true, type: "dispose" })
      return
    }

    if (message.type === "stream-abort") {
      activeStreams.get(message.requestId)?.abort()
      activeStreams.delete(message.requestId)
      return
    }

    if (message.type === "stream") {
      const runner = await modelPromise
      const controller = new AbortController()
      activeStreams.set(message.requestId, controller)
      try {
        const [input, rawOptions] = message.args
        const streamOptions: LocalModelStreamOptions = {
          ...(rawOptions as Record<string, unknown> | undefined),
          signal: controller.signal,
        }
        for await (const chunk of runPipelineStream(runner, input, streamOptions)) {
          if (chunk.token) {
            parentPort?.postMessage({
              id,
              requestId: message.requestId,
              type: "stream-chunk",
              token: chunk.token,
            })
          }
        }
        parentPort?.postMessage({
          id,
          requestId: message.requestId,
          ok: true,
          type: "stream-end",
        })
      } catch (streamError) {
        parentPort?.postMessage({
          id,
          requestId: message.requestId,
          ok: false,
          type: "stream-end",
          error: streamError instanceof Error ? streamError.message : String(streamError),
        })
      } finally {
        activeStreams.delete(message.requestId)
      }
      return
    }

    const runner = await modelPromise
    const result = await runner(...message.args)

    if (message.transfer === "typed-array") {
      const { value, transfer } = serializeWorkerTransferable(result)
      parentPort?.postMessage(
        { id, requestId: message.requestId, ok: true, type: "run", result: value },
        transfer as unknown as import("node:worker_threads").Transferable[],
      )
      return
    }

    parentPort?.postMessage({
      id,
      requestId: message.requestId,
      ok: true,
      type: "run",
      result: serializeWorkerResult(result),
    })
  } catch (error) {
    parentPort?.postMessage({
      id,
      requestId: message.type === "run" || message.type === "stream" ? message.requestId : undefined,
      ok: false,
      type: message.type,
      error: error instanceof Error ? error.message : String(error),
    })
  }
})
