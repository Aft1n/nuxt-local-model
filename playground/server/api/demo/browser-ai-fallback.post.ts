import { toVector } from "../../utils/demo-memory"
import { getLocalModel } from "../../../../src/runtime/server"

const KNOWLEDGE_SNIPPETS = [
  "Local inference in Nuxt keeps user prompts on your own hardware, eliminating third-party API latency and recurring per-token costs.",
  "Nuxt server workers isolate heavy embeddings and ONNX runtime sessions off the main event loop while serverLimits enforce concurrency caps and idle LRU cleanup.",
  "Decision models run local ONNX classifiers with SHA-256 asset verification and optional disk or OPFS caching so restarts stay fast.",
  "Modular runtime subpaths ensure client bundles ship zero Transformers.js or WASM weights unless explicitly imported by a browser route.",
  "Client-side runtimes auto-negotiate WebGPU vs. WASM execution and stream tokens over transferable buffers or Chrome's built-in Prompt API.",
  "nuxt-local-model supports multiple execution backends including Transformers.js, LiteRT, GGUF via llama.cpp/wllama, and browser-ai with automatic fallback.",
] as const

interface EmbeddedSnippet {
  text: string
  embedding: number[]
}

let cachedSnippets: EmbeddedSnippet[] | null = null

function cosineSimilarity(a: number[], b: number[]): number {
  const len = Math.min(a.length, b.length)
  let dot = 0
  let aNorm = 0
  let bNorm = 0
  for (let i = 0; i < len; i += 1) {
    const av = a[i] ?? 0
    const bv = b[i] ?? 0
    dot += av * bv
    aNorm += av * av
    bNorm += bv * bv
  }
  const denom = Math.sqrt(aNorm) * Math.sqrt(bNorm)
  return denom === 0 ? 0 : dot / denom
}

async function getEmbeddedSnippets(embed: (input: string) => Promise<unknown>): Promise<EmbeddedSnippet[]> {
  if (cachedSnippets) return cachedSnippets
  const embedded: EmbeddedSnippet[] = []
  for (const text of KNOWLEDGE_SNIPPETS) {
    embedded.push({
      text,
      embedding: toVector(await embed(text)),
    })
  }
  cachedSnippets = embedded
  return embedded
}

export default defineEventHandler(async (event) => {
  const body = await readBody<{ prompt?: unknown }>(event)
  const prompt = typeof body?.prompt === "string" ? body.prompt.trim() : ""

  if (!prompt) {
    throw createError({
      statusCode: 400,
      statusMessage: "Prompt is required",
    })
  }

  const embedder = await getLocalModel("embedding", {
    pooling: "mean",
    normalize: true,
    transfer: "typed-array",
  })

  const snippets = await getEmbeddedSnippets((text) => embedder(text))
  const promptEmbedding = toVector(await embedder(prompt))

  const topTwo = snippets
    .map((item) => ({
      text: item.text,
      score: cosineSimilarity(promptEmbedding, item.embedding),
    }))
    .sort((a, b) => b.score - a.score)
    .slice(0, 2)
    .map((item) => item.text)

  const replyText = topTwo.length > 0
    ? topTwo.join(" ")
    : KNOWLEDGE_SNIPPETS.slice(0, 2).join(" ")

  setHeader(event, "content-type", "text/plain; charset=utf-8")
  setHeader(event, "cache-control", "no-store")

  const encoder = new TextEncoder()
  const tokens = replyText.split(/(\s+)/).filter((part) => part.length > 0)

  const stream = new ReadableStream<Uint8Array>({
    async start(controller) {
      try {
        for (const token of tokens) {
          controller.enqueue(encoder.encode(token))
          await new Promise((resolve) => setTimeout(resolve, 20))
        }
        controller.close()
      } catch (err) {
        controller.error(err)
      }
    },
  })

  return sendStream(event, stream)
})
