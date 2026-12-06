/**
 * Shared ONNX Runtime loader, abort guard, bounded fetch, and session release
 * helpers used by all bundled decision adapters.
 */

/** Minimal structural view of an ONNX Runtime tensor. */
export interface OrtTensor {
  data: ArrayLike<number> | number[]
  /** Output rank. Both `onnxruntime-node` and `onnxruntime-web` expose `dims`. */
  dims?: readonly number[]
  /** Some runtimes name it `shape` instead; treated as an alias. */
  shape?: readonly number[]
}

export interface OrtSession {
  run(feeds: Record<string, unknown>): Promise<Record<string, OrtTensor>>
}

export interface OrtLike {
  InferenceSession: {
    create(path: string | Uint8Array | ArrayBufferLike, options?: Record<string, unknown>): Promise<OrtSession>
  }
  // ORT accepts bigint-backed typed arrays for `int64` feeds.
  Tensor: new (type: string, data: ArrayLike<number | bigint> | number[], dims?: number[]) => unknown
}

export const DEFAULT_TEXT_FETCH_TIMEOUT_MS = 30_000
export const DEFAULT_WEIGHTS_FETCH_TIMEOUT_MS = 120_000

/** `onnxruntime-web` in the browser, `onnxruntime-node` elsewhere. */
export async function loadOnnxRuntime(): Promise<OrtLike> {
  const runtime = globalThis as { document?: unknown; window?: unknown }
  const isBrowser = typeof runtime.document !== "undefined" && typeof runtime.window !== "undefined"
  // Runtime-selected specifier over optional peers: a static import would
  // resolve at build time and force one runtime into the browser bundle.
  const specifier = isBrowser ? "onnxruntime-web" : "onnxruntime-node"

  try {
    return (await import(/* @vite-ignore */ specifier)) as OrtLike
  } catch (cause) {
    throw new Error(
      `Decision models need ONNX Runtime. Install the optional peer dependency \`${specifier}\` to run them locally.`,
      { cause },
    )
  }
}

/** ORT cannot interrupt a run, so aborts are checked at entry and exit. */
export function throwIfAborted(signal: AbortSignal | undefined): void {
  if (signal?.aborted) {
    throw signal.reason instanceof Error
      ? signal.reason
      : new DOMException("The operation was aborted.", "AbortError")
  }
}

/**
 * Release an ORT session cleanly across `onnxruntime-node` / `onnxruntime-web`
 * versions. Runtimes exposing no release method keep the session until GC.
 */
export async function releaseOrtSession(session: OrtSession): Promise<void> {
  const releasable = session as OrtSession & {
    release?: () => Promise<void> | void
    close?: () => Promise<void> | void
    dispose?: () => Promise<void> | void
  }
  await (releasable.release ?? releasable.close ?? releasable.dispose)?.call(session)
}

/**
 * Fetch a remote model asset over `http:`/`https:` with a timeout when no
 * custom abort signal is supplied and the host supports `AbortSignal.timeout`.
 */
export async function fetchRemoteAsset(
  fetchImpl: typeof globalThis.fetch | undefined,
  url: string,
  timeoutMs: number,
  context: string,
): Promise<Response> {
  let parsed: URL
  try {
    parsed = new URL(url)
  } catch {
    throw new Error(`${context}: invalid URL "${url}".`)
  }
  if (parsed.protocol !== "https:" && parsed.protocol !== "http:") {
    throw new Error(`${context}: disallowed URL protocol "${parsed.protocol}" for "${url}".`)
  }

  const impl = fetchImpl ?? globalThis.fetch
  if (typeof impl !== "function") {
    throw new Error(
      `${context}: no \`fetch\` available to download ${url}. `
      + "Pass one via the `fetch` option when running outside a platform that provides it.",
    )
  }

  const signal = typeof AbortSignal !== "undefined" && typeof AbortSignal.timeout === "function"
    ? AbortSignal.timeout(timeoutMs)
    : undefined

  return signal ? impl(url, { signal }) : impl(url)
}
