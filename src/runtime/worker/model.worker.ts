import type { LocalModelPipeline, LocalModelStreamOptions, LocalModelTask, LocalModelTransferMode } from "../types"
import { serializeWorkerResult, serializeWorkerTransferable } from "../shared/serialize"
import { runPipelineStream } from "../shared/stream-helper"
import { applyLocalModelEnvironment } from "../utils"

type InitMessage = {
  type: "init"
  id: string
  task: LocalModelTask
  model: string
  options?: Record<string, unknown>
  cacheDir?: string
  allowRemoteModels?: boolean
  allowLocalModels?: boolean
  debug?: boolean
}

type RunMessage = {
  type: "run"
  id: string
  requestId: string
  args: unknown[]
  transfer?: LocalModelTransferMode
}

type StreamMessage = {
  type: "stream"
  id: string
  requestId: string
  args: unknown[]
}

type StreamAbortMessage = {
  type: "stream-abort"
  id: string
  requestId: string
}

type DisposeMessage = {
  type: "dispose"
  id: string
}

type Message = InitMessage | RunMessage | StreamMessage | StreamAbortMessage | DisposeMessage

const pipelines = new Map<string, Promise<LocalModelPipeline>>()
const activeStreams = new Map<string, AbortController>()

self.onmessage = async (event: MessageEvent<Message>) => {
  const message = event.data

  try {
    if (message.type === "init") {
      if (message.debug) {
        self.postMessage({
          id: message.id,
          type: "debug",
          message: "init-start",
          meta: { task: message.task, model: message.model },
        })
      }

      await applyLocalModelEnvironment({
        cacheDir: message.cacheDir || "./.ai-models",
        allowRemoteModels: message.allowRemoteModels ?? true,
        allowLocalModels: message.allowLocalModels ?? false,
      })

      if (!pipelines.has(message.id)) {
        const { pipeline } = await import("@huggingface/transformers")
        const pipelineFactory = pipeline as unknown as (
          task: LocalModelTask,
          model: string,
          options?: Record<string, unknown>,
        ) => Promise<LocalModelPipeline>
        const pending = pipelineFactory(message.task, message.model, {
          ...message.options,
          progress_callback: (progressEvent: unknown) => {
            self.postMessage({
              id: message.id,
              type: "progress",
              event: progressEvent,
            })
          },
        }).catch((error) => {
          pipelines.delete(message.id)
          throw error
        })
        pipelines.set(message.id, pending)
      }

      await pipelines.get(message.id)

      if (message.debug) {
        self.postMessage({
          id: message.id,
          type: "debug",
          message: "pipeline-ready",
          meta: { task: message.task, model: message.model },
        })
      }

      self.postMessage({ id: message.id, ok: true, type: "init" })
      return
    }

    if (message.type === "dispose") {
      const pending = pipelines.get(message.id)
      pipelines.delete(message.id)
      for (const [reqId, controller] of activeStreams) {
        controller.abort()
        activeStreams.delete(reqId)
      }
      if (pending) {
        await pending.then(
          loaded => Promise.resolve(loaded.dispose?.()).catch(() => {}),
          () => {},
        )
      }
      self.postMessage({ id: message.id, ok: true, type: "dispose" })
      return
    }

    if (message.type === "stream-abort") {
      activeStreams.get(message.requestId)?.abort()
      activeStreams.delete(message.requestId)
      return
    }

    if (message.type === "stream") {
      const model = pipelines.get(message.id)
      if (!model) throw new Error("Model pipeline is not initialized.")
      const resolved = await model
      const controller = new AbortController()
      activeStreams.set(message.requestId, controller)
      try {
        const [input, rawOptions] = message.args
        const streamOptions: LocalModelStreamOptions = {
          ...(rawOptions as Record<string, unknown> | undefined),
          signal: controller.signal,
        }
        for await (const chunk of runPipelineStream(resolved, input, streamOptions)) {
          if (chunk.token) {
            self.postMessage({
              id: message.id,
              requestId: message.requestId,
              type: "stream-chunk",
              token: chunk.token,
            })
          }
        }
        self.postMessage({
          id: message.id,
          requestId: message.requestId,
          ok: true,
          type: "stream-end",
        })
      } catch (streamError) {
        self.postMessage({
          id: message.id,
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

    const model = pipelines.get(message.id)
    if (!model) throw new Error("Model pipeline is not initialized.")
    const resolved = await model
    const result = await resolved(...message.args)

    if (message.transfer === "typed-array") {
      const { value, transfer } = serializeWorkerTransferable(result)
      self.postMessage(
        { id: message.id, requestId: message.requestId, ok: true, type: "run", result: value },
        { transfer },
      )
      return
    }

    self.postMessage({
      id: message.id,
      requestId: message.requestId,
      ok: true,
      type: "run",
      result: serializeWorkerResult(result),
    })
  } catch (error) {
    self.postMessage({
      id: message.id,
      requestId: message.type === "run" || message.type === "stream" ? message.requestId : undefined,
      ok: false,
      type: message.type,
      error: error instanceof Error ? error.message : String(error),
    })
  }
}
