import type { LocalModelServerLimits } from "../types"

interface Waiter {
  resolve: () => void
  reject: (reason: Error) => void
  timer?: ReturnType<typeof setTimeout>
}

/**
 * FIFO semaphore bounding concurrent inferences on a single server model so
 * simultaneous requests do not thrash CPU threads or cause OOM spikes.
 */
export class ConcurrencyLimiter {
  private active = 0
  private readonly queue: Waiter[] = []

  constructor(
    private readonly maxConcurrency?: number,
    private readonly queueTimeoutMs?: number,
  ) {}

  async run<T>(task: () => Promise<T>, label = "model"): Promise<T> {
    const limit = this.maxConcurrency
    if (!limit || limit <= 0) {
      return task()
    }

    if (this.active >= limit) {
      await this.acquire(label)
    } else {
      this.active += 1
    }

    try {
      return await task()
    } finally {
      this.release()
    }
  }

  private acquire(label: string): Promise<void> {
    return new Promise((resolve, reject) => {
      const waiter: Waiter = { resolve, reject }
      if (this.queueTimeoutMs && this.queueTimeoutMs > 0) {
        waiter.timer = setTimeout(() => {
          const index = this.queue.indexOf(waiter)
          if (index >= 0) this.queue.splice(index, 1)
          reject(new Error(`Model "${label}" concurrency queue timed out after ${this.queueTimeoutMs}ms.`))
        }, this.queueTimeoutMs)
        waiter.timer.unref?.()
      }
      this.queue.push(waiter)
    })
  }

  private release(): void {
    const next = this.queue.shift()
    if (next) {
      if (next.timer) clearTimeout(next.timer)
      next.resolve()
      return
    }
    this.active = Math.max(0, this.active - 1)
  }
}

interface PoolEntry<T> {
  key: string
  value: T
  activeRuns: number
  idleTimer?: ReturnType<typeof setTimeout>
  dispose: () => Promise<void>
}

/**
 * Tracks loaded server runners with LRU + idle-TTL eviction so unused models
 * release memory automatically while active inferences are never disrupted.
 */
export class ServerModelPool<T> {
  private readonly entries = new Map<string, PoolEntry<T>>()

  register(
    key: string,
    value: T,
    dispose: () => Promise<void>,
    limits?: LocalModelServerLimits,
  ): void {
    const existing = this.entries.get(key)
    if (existing?.idleTimer) clearTimeout(existing.idleTimer)
    this.entries.delete(key)
    this.entries.set(key, {
      key,
      value,
      activeRuns: 0,
      dispose,
    })
    this.armIdleTimer(key, limits)
    this.evictExcess(limits, key)
  }

  touch(key: string, limits?: LocalModelServerLimits): void {
    const entry = this.entries.get(key)
    if (!entry) return
    this.entries.delete(key)
    this.entries.set(key, entry)
    if (entry.activeRuns === 0) {
      this.armIdleTimer(key, limits)
    }
  }

  beginRun(key: string): void {
    const entry = this.entries.get(key)
    if (!entry) return
    this.entries.delete(key)
    this.entries.set(key, entry)
    entry.activeRuns += 1
    if (entry.idleTimer) {
      clearTimeout(entry.idleTimer)
      entry.idleTimer = undefined
    }
  }

  endRun(key: string, limits?: LocalModelServerLimits): void {
    const entry = this.entries.get(key)
    if (!entry) return
    entry.activeRuns = Math.max(0, entry.activeRuns - 1)
    if (entry.activeRuns === 0) {
      this.armIdleTimer(key, limits)
      this.evictExcess(limits)
    }
  }

  remove(key: string): void {
    const entry = this.entries.get(key)
    if (!entry) return
    if (entry.idleTimer) clearTimeout(entry.idleTimer)
    this.entries.delete(key)
  }

  size(): number {
    return this.entries.size
  }

  async reset(): Promise<void> {
    const snapshot = [...this.entries.values()]
    this.entries.clear()
    for (const entry of snapshot) {
      if (entry.idleTimer) clearTimeout(entry.idleTimer)
    }
    await Promise.all(
      snapshot.map(entry => Promise.resolve(entry.dispose()).catch(() => {})),
    )
  }

  private armIdleTimer(key: string, limits?: LocalModelServerLimits): void {
    const entry = this.entries.get(key)
    if (!entry) return
    if (entry.idleTimer) {
      clearTimeout(entry.idleTimer)
      entry.idleTimer = undefined
    }
    const ttl = limits?.idleTimeoutMs
    if (!ttl || ttl <= 0 || entry.activeRuns > 0) return

    entry.idleTimer = setTimeout(() => {
      const current = this.entries.get(key)
      if (!current || current.activeRuns > 0) return
      this.entries.delete(key)
      void Promise.resolve(current.dispose()).catch(() => {})
    }, ttl)
    entry.idleTimer.unref?.()
  }

  private evictExcess(limits?: LocalModelServerLimits, protectKey?: string): void {
    const max = limits?.maxLoadedModels
    if (!max || max <= 0 || this.entries.size <= max) return

    for (const [candidateKey, candidate] of this.entries) {
      if (this.entries.size <= max) break
      if (candidateKey === protectKey || candidate.activeRuns > 0) continue
      if (candidate.idleTimer) clearTimeout(candidate.idleTimer)
      this.entries.delete(candidateKey)
      void Promise.resolve(candidate.dispose()).catch(() => {})
    }
  }
}
