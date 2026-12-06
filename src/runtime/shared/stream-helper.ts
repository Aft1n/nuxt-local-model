import type { LocalModelPipeline, LocalModelStreamChunk, LocalModelStreamOptions } from "../types"

export interface AsyncQueue<T> extends AsyncIterable<T> {
  push(item: T): void
  close(): void
  fail(error: unknown): void
}

/**
 * Minimal push-pull async iterable queue with zero external dependencies.
 */
export function createAsyncTokenQueue<T>(signal?: AbortSignal): AsyncQueue<T> {
  const buffer: T[] = []
  const waiters: Array<{ resolve: (res: IteratorResult<T>) => void; reject: (err: unknown) => void }> = []
  let closed = false
  let failure: unknown = null
  let hasFailure = false

  const abortError = () =>
    signal?.reason instanceof Error
      ? signal.reason
      : new DOMException("The operation was aborted.", "AbortError")

  const fail = (error: unknown) => {
    if (closed || hasFailure) return
    hasFailure = true
    failure = error
    while (waiters.length > 0) {
      waiters.shift()!.reject(error)
    }
  }

  const onAbort = () => fail(abortError())
  if (signal) {
    if (signal.aborted) {
      hasFailure = true
      failure = abortError()
    } else {
      signal.addEventListener("abort", onAbort, { once: true })
    }
  }

  const cleanup = () => {
    if (signal) signal.removeEventListener("abort", onAbort)
  }

  return {
    push(item: T) {
      if (closed || hasFailure) return
      const waiter = waiters.shift()
      if (waiter) {
        waiter.resolve({ value: item, done: false })
        return
      }
      buffer.push(item)
    },
    close() {
      if (closed || hasFailure) return
      closed = true
      cleanup()
      while (waiters.length > 0) {
        waiters.shift()!.resolve({ value: undefined as unknown as T, done: true })
      }
    },
    fail(error: unknown) {
      cleanup()
      fail(error)
    },
    [Symbol.asyncIterator](): AsyncIterator<T> {
      return {
        next(): Promise<IteratorResult<T>> {
          if (buffer.length > 0) {
            return Promise.resolve({ value: buffer.shift()!, done: false })
          }
          if (hasFailure) {
            return Promise.reject(failure)
          }
          if (closed) {
            return Promise.resolve({ value: undefined as unknown as T, done: true })
          }
          return new Promise<IteratorResult<T>>((resolve, reject) => {
            waiters.push({ resolve, reject })
          })
        },
        return(): Promise<IteratorResult<T>> {
          closed = true
          cleanup()
          return Promise.resolve({ value: undefined as unknown as T, done: true })
        },
      }
    },
  }
}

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
