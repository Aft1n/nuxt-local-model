function serializeInternal(value: unknown, seen: WeakSet<object>): unknown {
  if (value === null || value === undefined || typeof value !== "object") return value

  if (ArrayBuffer.isView(value)) {
    if (value instanceof DataView) {
      return Array.from(new Uint8Array(value.buffer, value.byteOffset, value.byteLength))
    }
    if (value instanceof BigInt64Array || value instanceof BigUint64Array) {
      return Array.from(value, Number)
    }
    return Array.from(value as unknown as ArrayLike<number>)
  }

  if (value instanceof Date) {
    return value.toISOString()
  }

  if (seen.has(value)) {
    return "[Circular]"
  }
  seen.add(value)

  try {
    if (Array.isArray(value)) {
      return value.map(item => serializeInternal(item, seen))
    }

    if (value instanceof Map) {
      return Object.fromEntries(
        Array.from(value.entries(), ([key, entry]) => [String(key), serializeInternal(entry, seen)]),
      )
    }

    if (value instanceof Set) {
      return Array.from(value.values(), item => serializeInternal(item, seen))
    }

    const candidate = value as Record<string, unknown> & {
      toJSON?: () => unknown
      tolist?: () => unknown
      data?: unknown
    }

    if (typeof candidate.tolist === "function") {
      return serializeInternal(candidate.tolist(), seen)
    }

    if (typeof candidate.toJSON === "function") {
      const json = candidate.toJSON()
      if (json !== value) return serializeInternal(json, seen)
    }

    if (candidate.data !== undefined) {
      return {
        data: serializeInternal(candidate.data, seen),
        shape: serializeInternal(candidate.shape, seen),
        dims: serializeInternal(candidate.dims, seen),
        type: candidate.type,
      }
    }

    const plain: Record<string, unknown> = {}
    for (const [key, entry] of Object.entries(candidate)) {
      plain[key] = serializeInternal(entry, seen)
    }
    return plain
  } finally {
    seen.delete(value)
  }
}

export function serializeWorkerResult(value: unknown): unknown {
  return serializeInternal(value, new WeakSet<object>())
}

function detachSafeView(view: ArrayBufferView): ArrayBufferView {
  if (view instanceof DataView) {
    const copy = new Uint8Array(view.byteLength)
    copy.set(new Uint8Array(view.buffer, view.byteOffset, view.byteLength))
    return copy
  }
  // If a typed array is a sub-view of a larger slab (or backed by SharedArrayBuffer),
  // copy its exact byte range into a fresh standalone ArrayBuffer before transferring.
  if (
    !(view.buffer instanceof ArrayBuffer)
    || view.byteOffset !== 0
    || view.byteLength !== view.buffer.byteLength
  ) {
    const copy = new Uint8Array(view.byteLength)
    copy.set(new Uint8Array(view.buffer, view.byteOffset, view.byteLength))
    const Ctor = view.constructor as new (buffer: ArrayBuffer) => ArrayBufferView
    return new Ctor(copy.buffer)
  }
  return view
}

function serializeTransferableInternal(
  value: unknown,
  seen: WeakSet<object>,
  buffers: Set<ArrayBuffer>,
): unknown {
  if (value === null || value === undefined || typeof value !== "object") return value

  if (ArrayBuffer.isView(value)) {
    const owned = detachSafeView(value)
    if (owned.buffer instanceof ArrayBuffer) {
      buffers.add(owned.buffer)
    }
    return owned
  }

  if (value instanceof ArrayBuffer) {
    buffers.add(value)
    return value
  }

  if (value instanceof Date) {
    return value.toISOString()
  }

  if (seen.has(value)) {
    return "[Circular]"
  }
  seen.add(value)

  try {
    if (Array.isArray(value)) {
      return value.map(item => serializeTransferableInternal(item, seen, buffers))
    }

    if (value instanceof Map) {
      return Object.fromEntries(
        Array.from(value.entries(), ([key, entry]) => [String(key), serializeTransferableInternal(entry, seen, buffers)]),
      )
    }

    if (value instanceof Set) {
      return Array.from(value.values(), item => serializeTransferableInternal(item, seen, buffers))
    }

    const candidate = value as Record<string, unknown> & {
      data?: unknown
      dims?: unknown
      shape?: unknown
      type?: unknown
    }

    // For Tensor-like objects, keep `data` as a transferable TypedArray instead of calling `tolist()`.
    if (candidate.data !== undefined && ArrayBuffer.isView(candidate.data)) {
      return {
        data: serializeTransferableInternal(candidate.data, seen, buffers),
        shape: serializeTransferableInternal(candidate.shape, seen, buffers),
        dims: serializeTransferableInternal(candidate.dims, seen, buffers),
        type: candidate.type,
      }
    }

    const plain: Record<string, unknown> = {}
    for (const [key, entry] of Object.entries(candidate)) {
      if (typeof entry === "function") continue
      plain[key] = serializeTransferableInternal(entry, seen, buffers)
    }
    return plain
  } finally {
    seen.delete(value)
  }
}

/**
 * Serialize a worker output while preserving `TypedArray` / `ArrayBuffer`
 * instances and collecting their underlying `ArrayBuffer`s for zero-copy
 * `postMessage(..., transfer)`.
 */
export function serializeWorkerTransferable(value: unknown): {
  value: unknown
  transfer: ArrayBuffer[]
} {
  const buffers = new Set<ArrayBuffer>()
  const serialized = serializeTransferableInternal(value, new WeakSet<object>(), buffers)
  return {
    value: serialized,
    transfer: [...buffers],
  }
}
