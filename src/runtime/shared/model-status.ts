import type { LocalModelDevice, LocalModelStatusSnapshot } from "../types"

type StatusListener = (snapshot: LocalModelStatusSnapshot) => void

interface StatusStore {
  snapshots: Map<string, LocalModelStatusSnapshot>
  listeners: Map<string, Set<StatusListener>>
}

const statusStoreSymbol = Symbol.for("nuxt-local-model:status-store")

function getStore(): StatusStore {
  const host = globalThis as Record<PropertyKey, unknown>
  if (!host[statusStoreSymbol]) {
    host[statusStoreSymbol] = {
      snapshots: new Map<string, LocalModelStatusSnapshot>(),
      listeners: new Map<string, Set<StatusListener>>(),
    }
  }
  return host[statusStoreSymbol] as StatusStore
}

function createInitialSnapshot(name: string): LocalModelStatusSnapshot {
  return {
    name,
    status: "idle",
    progress: 0,
    loadedBytes: 0,
    totalBytes: 0,
  }
}

export function getModelStatus(name: string): LocalModelStatusSnapshot {
  const store = getStore()
  return store.snapshots.get(name) ?? createInitialSnapshot(name)
}

export function updateModelStatus(
  name: string,
  patch: Partial<Omit<LocalModelStatusSnapshot, "name">>,
): LocalModelStatusSnapshot {
  const store = getStore()
  const current = store.snapshots.get(name) ?? createInitialSnapshot(name)
  const next: LocalModelStatusSnapshot = {
    ...current,
    ...patch,
    name,
  }
  store.snapshots.set(name, next)
  const subs = store.listeners.get(name)
  if (subs) {
    for (const listener of subs) {
      listener(next)
    }
  }
  return next
}

export function subscribeModelStatus(
  name: string,
  listener: StatusListener,
): () => void {
  const store = getStore()
  let subs = store.listeners.get(name)
  if (!subs) {
    subs = new Set<StatusListener>()
    store.listeners.set(name, subs)
  }
  subs.add(listener)
  return () => {
    subs.delete(listener)
    if (subs.size === 0) {
      store.listeners.delete(name)
    }
  }
}

export function resetModelStatuses(): void {
  const store = getStore()
  store.snapshots.clear()
  store.listeners.clear()
}

export interface TransformersProgressEvent {
  status?: string
  file?: string
  progress?: number
  loaded?: number
  total?: number
}

/**
 * Create a Transformers.js `progress_callback` handler that aggregates bytes
 * across multiple weight/tokenizer files and updates the reactive status store.
 */
export function createTransformersProgressHandler(name: string) {
  const fileBytes = new Map<string, { loaded: number; total: number }>()

  return (event: TransformersProgressEvent) => {
    if (!event || typeof event !== "object") return

    if (event.status === "ready") {
      updateModelStatus(name, {
        status: "ready",
        progress: 100,
        error: undefined,
      })
      return
    }

    const fileKey = event.file || "__default__"
    if (typeof event.loaded === "number" && typeof event.total === "number" && event.total > 0) {
      fileBytes.set(fileKey, { loaded: event.loaded, total: event.total })
    } else if (event.status === "done") {
      const prev = fileBytes.get(fileKey)
      if (prev && prev.total > 0) {
        fileBytes.set(fileKey, { loaded: prev.total, total: prev.total })
      }
    }

    let loadedBytes = 0
    let totalBytes = 0
    for (const entry of fileBytes.values()) {
      loadedBytes += entry.loaded
      totalBytes += entry.total
    }

    const computedProgress = totalBytes > 0
      ? Math.round((loadedBytes / totalBytes) * 100)
      : typeof event.progress === "number"
        ? Math.round(event.progress)
        : getModelStatus(name).progress

    const clamped = Math.min(100, Math.max(0, computedProgress))
    updateModelStatus(name, {
      status: "downloading",
      progress: clamped,
      loadedBytes,
      totalBytes,
      ...(event.file ? { file: event.file } : {}),
    })
  }
}

/**
 * Probe browser WebGPU availability and `navigator.deviceMemory`, picking the
 * best default `device` (`"webgpu"` -> `"wasm"`) and quantized `dtype` unless
 * the caller explicitly specified them.
 */
export async function negotiateBrowserExecution(
  options: Record<string, unknown> = {},
): Promise<{
  device: LocalModelDevice
  dtype?: string
  options: Record<string, unknown>
}> {
  const explicitDevice = typeof options.device === "string" && options.device !== "auto"
    ? (options.device as LocalModelDevice)
    : undefined
  const explicitDtype = typeof options.dtype === "string" ? options.dtype : undefined

  if (explicitDevice) {
    return {
      device: explicitDevice,
      dtype: explicitDtype,
      options: { ...options },
    }
  }

  const nav = (globalThis as {
    navigator?: {
      gpu?: { requestAdapter?: () => Promise<unknown> }
      deviceMemory?: number
    }
  }).navigator

  let hasWebGpu = false
  if (nav?.gpu && typeof nav.gpu.requestAdapter === "function") {
    try {
      const adapter = await nav.gpu.requestAdapter()
      hasWebGpu = Boolean(adapter)
    } catch {
      hasWebGpu = false
    }
  }

  const device: LocalModelDevice = hasWebGpu ? "webgpu" : "wasm"
  const lowMemory = typeof nav?.deviceMemory === "number" && nav.deviceMemory < 4
  const dtype = explicitDtype ?? (hasWebGpu ? (lowMemory ? "q4" : "fp16") : "q8")

  return {
    device,
    dtype,
    options: {
      ...options,
      device,
      ...(explicitDtype ? {} : { dtype }),
    },
  }
}
