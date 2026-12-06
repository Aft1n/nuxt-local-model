import { describe, expect, it, vi } from "vitest"
import { ConcurrencyLimiter, ServerModelPool } from "../../src/runtime/shared/server-limiter"

function deferred<T = void>() {
  let resolve!: (value: T) => void
  let reject!: (reason?: unknown) => void
  const promise = new Promise<T>((res, rej) => {
    resolve = res
    reject = rej
  })
  return { promise, resolve, reject }
}

describe("server concurrency limiter & LRU/TTL pool", () => {
  it("caps simultaneous runs at maxConcurrency in FIFO order", async () => {
    const limiter = new ConcurrencyLimiter(2)
    let active = 0
    let peak = 0
    const order: string[] = []
    const gates = [deferred(), deferred(), deferred()]

    const tasks = gates.map((gate, index) =>
      limiter.run(async () => {
        active += 1
        peak = Math.max(peak, active)
        order.push(`start-${index}`)
        await gate.promise
        order.push(`end-${index}`)
        active -= 1
        return index
      }, "embed"),
    )

    await Promise.resolve()
    expect(active).toBe(2)
    expect(peak).toBe(2)
    expect(order).toEqual(["start-0", "start-1"])

    gates[0]!.resolve()
    await new Promise(resolve => setTimeout(resolve, 0))
    expect(order).toContain("start-2")

    gates[1]!.resolve()
    gates[2]!.resolve()
    expect(await Promise.all(tasks)).toEqual([0, 1, 2])
    expect(peak).toBe(2)
  })

  it("rejects queued callers when queueTimeoutMs elapses", async () => {
    const limiter = new ConcurrencyLimiter(1, 25)
    const gate = deferred()
    const first = limiter.run(() => gate.promise, "slow")

    await expect(limiter.run(async () => "never", "slow")).rejects.toThrow(
      /concurrency queue timed out/,
    )

    gate.resolve()
    await first
  })

  it("evicts least-recently-used idle models while sparing active ones", async () => {
    const pool = new ServerModelPool<string>()
    const disposeA = vi.fn(async () => {})
    const disposeB = vi.fn(async () => {})
    const disposeC = vi.fn(async () => {})
    const limits = { maxLoadedModels: 2 }

    pool.register("a", "model-a", disposeA, limits)
    pool.register("b", "model-b", disposeB, limits)

    // Keep "a" actively running, touch "b" to keep order clear, then register "c".
    pool.beginRun("a")
    pool.register("c", "model-c", disposeC, limits)

    // "a" is active so idle "b" must be evicted instead.
    expect(disposeA).not.toHaveBeenCalled()
    expect(disposeB).toHaveBeenCalledTimes(1)
    expect(pool.size()).toBe(2)

    pool.endRun("a", limits)
    await pool.reset()
  })

  it("evicts idle models after idleTimeoutMs", async () => {
    vi.useFakeTimers()
    try {
      const pool = new ServerModelPool<string>()
      const dispose = vi.fn(async () => {})
      const limits = { idleTimeoutMs: 1000 }

      pool.register("a", "model-a", dispose, limits)
      pool.beginRun("a")

      // While active, idle timeout must not fire.
      await vi.advanceTimersByTimeAsync(2000)
      expect(dispose).not.toHaveBeenCalled()

      pool.endRun("a", limits)
      await vi.advanceTimersByTimeAsync(999)
      expect(dispose).not.toHaveBeenCalled()

      await vi.advanceTimersByTimeAsync(1)
      expect(dispose).toHaveBeenCalledTimes(1)
      expect(pool.size()).toBe(0)
    } finally {
      vi.useRealTimers()
    }
  })
})
