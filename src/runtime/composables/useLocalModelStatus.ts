import { computed, getCurrentScope, onScopeDispose, ref } from "vue"
import type { LocalModelName } from "../types"
import { getModelStatus, subscribeModelStatus } from "../shared/model-status"

/**
 * Reactive browser model download & hardware negotiation state for `name`.
 * Tracks `status`, `progress` (0..100), `loadedBytes`, `totalBytes`, active
 * `file`, negotiated `device` (`"webgpu"` / `"wasm"` / `"webnn"` / `"browser-ai"`),
 * `dtype`, and `error`.
 */
export function useLocalModelStatus(name: LocalModelName) {
  const snapshot = ref(getModelStatus(name))
  const unsubscribe = subscribeModelStatus(name, (next) => {
    snapshot.value = next
  })

  if (getCurrentScope()) {
    onScopeDispose(unsubscribe)
  }

  return {
    snapshot,
    status: computed(() => snapshot.value.status),
    progress: computed(() => snapshot.value.progress),
    loadedBytes: computed(() => snapshot.value.loadedBytes),
    totalBytes: computed(() => snapshot.value.totalBytes),
    file: computed(() => snapshot.value.file),
    device: computed(() => snapshot.value.device),
    dtype: computed(() => snapshot.value.dtype),
    error: computed(() => snapshot.value.error),
    isLoading: computed(() =>
      snapshot.value.status === "probing"
      || snapshot.value.status === "downloading"
      || snapshot.value.status === "loading",
    ),
    isReady: computed(() => snapshot.value.status === "ready"),
  }
}
