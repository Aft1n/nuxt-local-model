import { createHash } from "node:crypto"
import { mkdtemp, rm } from "node:fs/promises"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { afterEach, describe, expect, expectTypeOf, it, vi } from "vitest"
import type { DecisionModelAdapter, DecisionQuestionMap, DecisionRequest, DecisionResult } from "../../src/runtime/types"
import { fetchCachedRemoteBytes, verifySha256Integrity } from "../../src/runtime/shared/decision-cache"

const tempDirs: string[] = []

afterEach(async () => {
  vi.unstubAllGlobals()
  await Promise.all(tempDirs.splice(0).map(dir => rm(dir, { recursive: true, force: true })))
})

async function makeTempDir() {
  const dir = await mkdtemp(join(tmpdir(), "nlm-cache-"))
  tempDirs.push(dir)
  return dir
}

function sha256Hex(bytes: Uint8Array): string {
  return `sha256-${createHash("sha256").update(bytes).digest("hex")}`
}

function sha256Base64(bytes: Uint8Array): string {
  return `sha256-${createHash("sha256").update(bytes).digest("base64")}`
}

describe("typed decision inference", () => {
  it("narrows choice, noul, and score answer types from the request questions", async () => {
    const stubAdapter: DecisionModelAdapter = {
      async decide<const TQuestions extends DecisionQuestionMap>(
        request: DecisionRequest<TQuestions>,
      ): Promise<DecisionResult<TQuestions>> {
        const answers: Record<string, unknown> = {}
        for (const [id, q] of Object.entries(request.questions)) {
          if (q.type === "choice") {
            const keys = Object.keys(q.criteria)
            answers[id] = {
              type: "choice",
              choice: keys[0]!,
              probabilities: Object.fromEntries(keys.map(k => [k, 1 / keys.length])),
              confidence: 0.5,
            }
          } else if (q.type === "score") {
            answers[id] = {
              type: "score",
              score: 1,
              probabilities: { "0": 0.5, "1": 0.5 },
            }
          } else {
            answers[id] = { type: "noul", noul: 0.9 }
          }
        }
        return { answers: answers as DecisionResult<TQuestions>["answers"] }
      },
    }

    const result = await stubAdapter.decide({
      state: "refund duplicate charge",
      questions: {
        department: {
          type: "choice",
          instructions: "Which team?",
          criteria: {
            billing: "invoices",
            technical: "bugs",
            other: "rest",
          },
        },
        wants_refund: {
          type: "noul",
          instructions: "Refund?",
        },
        urgency: {
          type: "score",
          instructions: "How urgent?",
          criteria: ["low", "high"],
        },
      },
    })

    expectTypeOf(result.answers.department.choice).toEqualTypeOf<"billing" | "technical" | "other">()
    expectTypeOf(result.answers.department.probabilities).toEqualTypeOf<Record<"billing" | "technical" | "other", number>>()
    expectTypeOf(result.answers.wants_refund.noul).toEqualTypeOf<number>()
    expectTypeOf(result.answers.urgency.score).toEqualTypeOf<number>()

    expect(result.answers.department.choice).toBe("billing")
    expect(result.answers.wants_refund.noul).toBe(0.9)
  })
})

describe("decision cache & SHA-256 integrity verification", () => {
  it("accepts both hex and base64 SHA-256 pins and rejects mismatches", async () => {
    const payload = new TextEncoder().encode("onnx-model-bytes")
    await expect(verifySha256Integrity(payload, sha256Hex(payload), "model.onnx")).resolves.toBeUndefined()
    await expect(verifySha256Integrity(payload, sha256Base64(payload), "model.onnx")).resolves.toBeUndefined()
    await expect(verifySha256Integrity(payload, `sha256-${"0".repeat(64)}`, "model.onnx"))
      .rejects.toThrow(/SHA-256 integrity mismatch/)
    await expect(verifySha256Integrity(payload, "md5-abc", "model.onnx"))
      .rejects.toThrow(/Invalid integrity pin/)
  })

  it("caches remote bytes to server cacheDir and reuses disk cache without re-fetching", async () => {
    const cacheDir = await makeTempDir()
    const payload = new Uint8Array([10, 20, 30, 40])
    const fetchImpl = vi.fn(async () => new Response(payload, { status: 200 })) as unknown as typeof fetch

    const first = await fetchCachedRemoteBytes({
      url: "https://example.com/models/triage/model.onnx",
      assetName: "model.onnx",
      isPrimaryModel: true,
      cache: true,
      cacheDir,
      integrity: sha256Hex(payload),
      fetchImpl,
      timeoutMs: 5000,
      context: "Test model",
    })
    expect(Array.from(first)).toEqual([10, 20, 30, 40])
    expect(fetchImpl).toHaveBeenCalledTimes(1)

    const second = await fetchCachedRemoteBytes({
      url: "https://example.com/models/triage/model.onnx",
      assetName: "model.onnx",
      isPrimaryModel: true,
      cache: true,
      cacheDir,
      integrity: sha256Hex(payload),
      fetchImpl,
      timeoutMs: 5000,
      context: "Test model",
    })
    expect(Array.from(second)).toEqual([10, 20, 30, 40])
    expect(fetchImpl).toHaveBeenCalledTimes(1)
  })

  it("does not write to disk cache when integrity verification fails", async () => {
    const cacheDir = await makeTempDir()
    const badBytes = new Uint8Array([1, 2, 3])
    const goodBytes = new Uint8Array([4, 5, 6])
    const fetchImpl = vi.fn()
      .mockResolvedValueOnce(new Response(badBytes, { status: 200 }))
      .mockResolvedValueOnce(new Response(goodBytes, { status: 200 })) as unknown as typeof fetch

    await expect(
      fetchCachedRemoteBytes({
        url: "https://example.com/models/triage/model.onnx",
        assetName: "model.onnx",
        isPrimaryModel: true,
        cache: true,
        cacheDir,
        integrity: sha256Hex(goodBytes),
        fetchImpl,
        timeoutMs: 5000,
        context: "Test model",
      }),
    ).rejects.toThrow(/SHA-256 integrity mismatch/)

    const recovered = await fetchCachedRemoteBytes({
      url: "https://example.com/models/triage/model.onnx",
      assetName: "model.onnx",
      isPrimaryModel: true,
      cache: true,
      cacheDir,
      integrity: sha256Hex(goodBytes),
      fetchImpl,
      timeoutMs: 5000,
      context: "Test model",
    })
    expect(Array.from(recovered)).toEqual([4, 5, 6])
    expect(fetchImpl).toHaveBeenCalledTimes(2)
  })

  it("uses browser Cache Storage when running in a window environment", async () => {
    const store = new Map<string, Response>()
    vi.stubGlobal("window", {})
    vi.stubGlobal("caches", {
      open: vi.fn(async () => ({
        match: vi.fn(async (url: string) => store.get(url)),
        put: vi.fn(async (url: string, res: Response) => {
          store.set(url, res)
        }),
        delete: vi.fn(async (url: string) => store.delete(url)),
      })),
    })

    const payload = new Uint8Array([9, 8, 7])
    const fetchImpl = vi.fn(async () => new Response(payload, { status: 200 })) as unknown as typeof fetch

    await fetchCachedRemoteBytes({
      url: "https://example.com/models/browser/model.onnx",
      assetName: "model.onnx",
      isPrimaryModel: true,
      cache: true,
      integrity: sha256Base64(payload),
      fetchImpl,
      timeoutMs: 5000,
      context: "Browser test",
    })
    const cached = await fetchCachedRemoteBytes({
      url: "https://example.com/models/browser/model.onnx",
      assetName: "model.onnx",
      isPrimaryModel: true,
      cache: true,
      integrity: sha256Base64(payload),
      fetchImpl,
      timeoutMs: 5000,
      context: "Browser test",
    })

    expect(Array.from(cached)).toEqual([9, 8, 7])
    expect(fetchImpl).toHaveBeenCalledTimes(1)
  })
})
