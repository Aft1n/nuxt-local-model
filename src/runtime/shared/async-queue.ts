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
