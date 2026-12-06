import type { LocalModelPipeline, LocalModelStreamChunk, LocalModelStreamOptions } from "../types"
import { createAsyncTokenQueue, type AsyncQueue } from "./async-queue"

export { createAsyncTokenQueue, type AsyncQueue }

/**
 * Stream tokens from a Transformers.js pipeline using `TextStreamer` when a
 * tokenizer is present, falling back to single-chunk output otherwise.
 */
export function runPipelineStream(
  loaded: LocalModelPipeline,
  input: unknown,
  options: LocalModelStreamOptions = {},
): AsyncIterable<LocalModelStreamChunk> {
  const { signal, ...callOptions } = options
  const queue = createAsyncTokenQueue<LocalModelStreamChunk>(signal)

  if (signal?.aborted) {
    return queue
  }

  void (async () => {
    try {
      const tokenizer = loaded.tokenizer
      if (tokenizer) {
        const { TextStreamer } = await import("@huggingface/transformers")
        if (typeof TextStreamer === "function") {
          const streamer = new TextStreamer(
            tokenizer as ConstructorParameters<typeof TextStreamer>[0],
            {
              skip_prompt: true,
              skip_special_tokens: true,
              callback_function: (token: string) => {
                if (token) queue.push({ token })
              },
            },
          )
          await loaded(input, { ...callOptions, streamer })
          queue.push({ token: "", done: true })
          queue.close()
          return
        }
      }

      const output = await loaded(input, callOptions)
      const text = extractTextOutput(output)
      if (text) queue.push({ token: text })
      queue.push({ token: "", done: true })
      queue.close()
    } catch (error) {
      queue.fail(error)
    }
  })()

  return queue
}

function extractTextOutput(output: unknown): string {
  if (typeof output === "string") return output
  if (Array.isArray(output) && output.length > 0) {
    const first = output[0] as { generated_text?: unknown; summary_text?: unknown; translation_text?: unknown }
    if (typeof first === "string") return first
    if (first && typeof first === "object") {
      if (typeof first.generated_text === "string") return first.generated_text
      if (typeof first.summary_text === "string") return first.summary_text
      if (typeof first.translation_text === "string") return first.translation_text
    }
  }
  return output === null || output === undefined ? "" : JSON.stringify(output)
}
