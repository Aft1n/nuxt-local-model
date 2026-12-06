<template>
  <main class="page">
    <header class="hero">
      <p class="eyebrow">nuxt-local-model playground</p>
      <h1>Server-run embeddings with an in-memory semantic search demo.</h1>
      <p class="lede">
        Add notes, let the Nuxt server embed them, and search them again without a database.
      </p>
    </header>

    <section class="panel">
      <div class="field">
        <label for="note">New note</label>
        <textarea id="note" v-model="note" rows="4" placeholder="Write note content..." />
      </div>
      <div class="actions">
        <button class="primary" :disabled="busy" @click="addNote">
          {{ busy ? "Working..." : "Run embedding" }}
        </button>
        <span class="status">{{ status }}</span>
      </div>
    </section>

    <section class="grid">
      <article class="panel">
        <div class="field">
          <label for="query">Search</label>
          <input
            id="query"
            v-model="query"
            type="text"
            placeholder="
            Search for local embedding models
          "
            @input="searchNotes"
          />
        </div>

        <div class="results">
          <div v-for="item in searchResults" :key="item.id" class="card">
            <div class="card-row">
              <span>{{ formatScore(item.score) }}</span>
            </div>
            <p>{{ item.content }}</p>
          </div>
        </div>
      </article>

      <article class="panel">
        <h2>Stored notes</h2>
        <div class="list">
          <div v-for="item in notes" :key="item.id" class="card">
            <div class="card-row">
              <span>{{ item.embedding.length > 0 ? `${item.embedding.length} dims` : "pending" }}</span>
            </div>
            <p>{{ item.content }}</p>
          </div>
        </div>
      </article>
    </section>

    <section class="panel">
      <h2>Classify messages with bekko</h2>
      <p class="lede">
        hotchpotch/bekko-system-one-v0-17m is fetched from the Hub on first use and runs on the
        server through the module's shared-prefix decision adapter.
      </p>

      <div class="list">
        <div class="field">
          <label for="sample">Sample message</label>
          <select id="sample" v-model="sample">
            <option v-for="option in bekkoSamples" :key="option" :value="option">
              {{ option }}
            </option>
          </select>
        </div>

        <div class="field">
          <label for="message">Message to classify</label>
          <textarea
            id="message"
            v-model="message"
            rows="4"
            placeholder="Write a customer message..."
          />
        </div>
      </div>

      <div class="actions">
        <button class="primary" :disabled="classifyBusy || !message.trim()" @click="classifyMessage">
          {{ classifyBusy ? "Classifying..." : "Classify" }}
        </button>
        <span class="status">{{ classifyStatus }}</span>
        <span v-if="classifyResult?.cached" class="status">disk cache enabled</span>
        <span v-if="elapsedMs !== null" class="status">{{ elapsedMs }} ms</span>
      </div>
    </section>

    <section v-if="classifyResult" class="grid">
      <article class="panel">
        <h2>Department</h2>
        <div class="results">
          <div class="card">
            <div class="card-row">
              <span>confidence</span>
              <span>{{ formatScore(classifyResult.answers.department.confidence ?? 0) }}</span>
            </div>
            <div
              v-for="(value, key) in classifyResult.answers.department.probabilities"
              :key="key"
              class="card-row"
            >
              <span>{{ key }}</span>
              <span>{{ formatScore(value) }}</span>
            </div>
            <p>{{ classifyResult.answers.department.choice }}</p>
          </div>
        </div>
      </article>

      <article class="panel">
        <h2>Wants refund?</h2>
        <div class="results">
          <div class="card">
            <div class="card-row">
              <span>P(yes)</span>
              <span>{{ formatScore(classifyResult.answers.wants_refund.noul) }}</span>
            </div>
            <div class="card-row">
              <span>confidence</span>
              <span>{{ formatScore(classifyResult.answers.wants_refund.confidence ?? 0) }}</span>
            </div>
            <div v-if="classifyResult.usage" class="card-row">
              <span>state tokens</span>
              <span>
                {{ classifyResult.usage.stateTokens
                }}<template v-if="classifyResult.usage.truncated"> (truncated)</template>
              </span>
            </div>
            <p>{{ classifyResult.answers.wants_refund.noul >= 0.5 ? "Yes" : "No" }}</p>
          </div>
        </div>
      </article>
    </section>

    <section class="panel">
      <h2>Browser Built-in AI streaming (engine: "browser-ai")</h2>
      <p class="lede">
        Imports the modular <code>nuxt-local-model/engines/browser-ai</code> subpath directly
        (zero Transformers.js or ONNX WASM shipped to the browser) with
        <code>useLocalModelStatus("browserAi")</code> and <code>.stream()</code>.
      </p>

      <div class="list">
        <div class="field">
          <label for="browser-prompt">Prompt</label>
          <textarea
            id="browser-prompt"
            v-model="browserPrompt"
            rows="3"
            placeholder="Ask the browser model something..."
          />
        </div>
      </div>

      <div class="actions">
        <button class="primary" :disabled="browserBusy || !browserPrompt.trim()" @click="streamBrowserAi">
          {{ browserBusy ? "Streaming..." : "Stream in browser" }}
        </button>
        <button v-if="browserBusy" class="secondary" type="button" @click="cancelBrowserAi">
          Cancel
        </button>
        <span class="badge" :data-state="browserAiAvailability">
          Chrome Built-in AI: {{ browserAiAvailabilityLabel }}
        </span>
        <span class="status">
          status: {{ browserModelStatus.status.value }}
          <template v-if="browserModelStatus.device.value">({{ browserModelStatus.device.value }})</template>
          · {{ browserModelStatus.progress.value }}%
        </span>
      </div>

      <p v-if="browserAiHint" class="hint">
        {{ browserAiHint }}
      </p>

      <div v-if="browserReply || browserError" class="results">
        <div class="card">
          <div class="card-row">
            <span>
              <template v-if="browserError">Error</template>
              <template v-else>
                Streamed reply
                <template v-if="browserBackend === 'browser-ai'"> · Chrome Built-in AI</template>
                <template v-else-if="browserBackend === 'server-fallback'"> · Server fallback</template>
              </template>
            </span>
          </div>
          <p>{{ browserError || browserReply }}</p>
        </div>
      </div>
    </section>
  </main>
</template>

<script setup lang="ts">
import { checkBrowserAiAvailability, createBrowserAiRunner } from "../../src/runtime/engines/browser-ai"
import type { LocalModelRunner, LocalModelStreamChunk, LocalModelStreamOptions } from "../../src/runtime/types"

type NoteItem = {
  id: string
  content: string
  embedding: number[]
}

type SearchItem = {
  id: string
  content: string
  score: number
}

type ChoiceAnswer = {
  type: "choice"
  choice: string
  probabilities: Record<string, number>
  confidence?: number
}

type NoulAnswer = {
  type: "noul"
  noul: number
  probabilities: Record<string, number>
  confidence?: number
}

type ClassifyResponse = {
  state: string
  department: "billing" | "technical" | "sales" | "other"
  cached: boolean
  answers: {
    department: ChoiceAnswer
    wants_refund: NoulAnswer
  }
  usage?: { stateTokens?: number; truncated?: boolean }
}

const note = ref("Transformers.js makes local embedding workflows easy in Nuxt.")
const query = ref("")
const busy = ref(false)
const status = ref("Ready")
const notes = ref<NoteItem[]>([])

const { data: notesData, refresh: refreshNotes } = await useFetch<NoteItem[]>("/api/demo/notes", {
  default: () => [],
})

const { data: searchData, refresh: refreshSearch } = await useFetch<SearchItem[]>(
  "/api/demo/search",
  {
    default: () => [],
    query: computed(() => ({ q: query.value })),
  },
)

watchEffect(() => {
  notes.value = notesData.value || []
})

onMounted(() => {
  void refreshNotes()
  void probeBrowserAi()
})

const searchResults = computed(() => searchData.value || [])

async function addNote() {
  const text = note.value.trim()
  if (!text) return
  busy.value = true
  status.value = "Embedding note on the server..."
  try {
    const created = await $fetch<{ ok: true; note: NoteItem }>("/api/demo/notes", {
      method: "POST",
      body: { text },
    })
    note.value = ""
    await refreshNotes()
    await refreshSearch()
    status.value = "Note stored in memory"
  } catch (error) {
    status.value = error instanceof Error ? error.message : "Failed to store note"
  } finally {
    busy.value = false
  }
}

async function searchNotes() {
  busy.value = true
  status.value = "Searching on the server..."
  try {
    await refreshSearch()
    status.value = "Search updated"
  } catch (error) {
    status.value = error instanceof Error ? error.message : "Search failed"
  } finally {
    busy.value = false
  }
}

function formatScore(score: number) {
  return `${Math.round(score * 100)}%`
}

const bekkoSamples = [
  "I was charged twice for order #4821. Please refund the duplicate payment.",
  "The dashboard crashes with a 500 error whenever I open the settings tab.",
  "Do you offer an annual plan? We'd like to upgrade from the starter tier.",
  "Can you send me a copy of last month's invoice?",
]

const sample = ref(bekkoSamples[0] ?? "")
const message = ref(bekkoSamples[0] ?? "")
const classifyBusy = ref(false)
const classifyStatus = ref("Ready")
const elapsedMs = ref<number | null>(null)
const classifyResult = ref<ClassifyResponse | null>(null)

watch(sample, (value: string) => {
  message.value = value
})

async function classifyMessage() {
  const state = message.value.trim()
  if (!state || classifyBusy.value) return
  classifyBusy.value = true
  classifyStatus.value = "Classifying on the server..."
  const started = performance.now()
  try {
    classifyResult.value = await $fetch<ClassifyResponse>("/api/bekko", {
      method: "POST",
      body: { state },
    })
    elapsedMs.value = Math.round(performance.now() - started)
    classifyStatus.value = "Classified"
  } catch (error) {
    classifyResult.value = null
    classifyStatus.value = error instanceof Error ? error.message : "Classification failed"
  } finally {
    classifyBusy.value = false
  }
}

const browserModelStatus = useLocalModelStatus("browserAi")
const browserPrompt = ref("Summarize why local inference in Nuxt is useful in two sentences.")
const browserBusy = ref(false)
const browserReply = ref("")
const browserError = ref("")
const browserAiAvailability = ref<"checking" | "available" | "downloadable" | "downloading" | "unavailable">("checking")
const browserBackend = ref<"" | "browser-ai" | "server-fallback">("")
const browserAbort = ref<AbortController | null>(null)

const browserAiAvailabilityLabel = computed(() => {
  switch (browserAiAvailability.value) {
    case "checking":
      return "checking..."
    case "available":
      return "available"
    case "downloadable":
      return "downloadable (falls back if stalled)"
    case "downloading":
      return "downloading (falls back if stalled)"
    case "unavailable":
      return "unavailable — auto server fallback ready"
  }
})

const browserAiHint = computed(() => {
  if (browserAiAvailability.value === "downloadable" || browserAiAvailability.value === "downloading") {
    return "Chrome downloads Gemini Nano on-device (~2-4 GB, requires ~22 GB free disk space; inspect chrome://on-device-internals). If the download stalls at 0%, it automatically falls back to the Nuxt server."
  }
  if (browserAiAvailability.value === "unavailable") {
    return "Chrome Built-in AI is unavailable in this browser, so requests automatically fall back to the Nuxt server embedding responder."
  }
  return ""
})

async function probeBrowserAi() {
  browserAiAvailability.value = await checkBrowserAiAvailability({ timeoutMs: 3000 })
}

function createServerFallbackRunner(): LocalModelRunner {
  async function* streamFallback(
    input: unknown,
    streamOptions: LocalModelStreamOptions = {},
  ): AsyncIterable<LocalModelStreamChunk> {
    const response = await fetch("/api/demo/browser-ai-fallback", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ prompt: String(input ?? "") }),
      signal: streamOptions.signal,
    })

    if (!response.ok) {
      const detail = await response.text().catch(() => "")
      throw new Error(detail || response.statusText || "Server fallback request failed")
    }

    if (!response.body) {
      const text = await response.text()
      if (text) yield { token: text }
      yield { token: "", done: true }
      return
    }

    const reader = response.body.getReader()
    const decoder = new TextDecoder()
    try {
      while (true) {
        const { done, value } = await reader.read()
        if (done) break
        const chunk = decoder.decode(value, { stream: true })
        if (chunk) yield { token: chunk }
      }
      const tail = decoder.decode()
      if (tail) yield { token: tail }
    } finally {
      reader.releaseLock()
    }
    yield { token: "", done: true }
  }

  return Object.assign(
    async (input: unknown) => {
      let full = ""
      for await (const chunk of streamFallback(input)) {
        full += chunk.token
      }
      return full
    },
    {
      stream: streamFallback,
    },
  ) as LocalModelRunner
}

function cancelBrowserAi() {
  browserAbort.value?.abort()
}

async function streamBrowserAi() {
  const prompt = browserPrompt.value.trim()
  if (!prompt || browserBusy.value) return
  const controller = new AbortController()
  browserAbort.value = controller
  browserBusy.value = true
  browserReply.value = ""
  browserError.value = ""
  browserBackend.value = ""
  let usedFallback = false

  try {
    const model = await createBrowserAiRunner({
      name: "browserAi",
      probeTimeoutMs: 3000,
      createTimeoutMs: 8000,
      signal: controller.signal,
      fallback: "server-fallback",
      loadFallback: async () => {
        usedFallback = true
        return createServerFallbackRunner()
      },
    })
    browserBackend.value = usedFallback ? "server-fallback" : "browser-ai"
    if (model.stream) {
      for await (const chunk of model.stream(prompt, { signal: controller.signal })) {
        browserReply.value += chunk.token
      }
    } else {
      browserReply.value = String(await model(prompt))
    }
  } catch (error) {
    if (controller.signal.aborted || (error instanceof Error && error.name === "AbortError")) {
      browserError.value = "Request cancelled."
    } else {
      browserError.value = error instanceof Error ? error.message : String(error)
    }
  } finally {
    browserAbort.value = null
    browserBusy.value = false
  }
}
</script>

<style scoped>
.page {
  min-height: 100vh;
  padding: 40px 20px 60px;
  background: linear-gradient(180deg, #f7f8fc 0%, #eef2ff 100%);
  color: #0f172a;
  font-family: Inter, ui-sans-serif, system-ui, sans-serif;
}

.hero,
.grid,
.panel {
  width: min(1080px, 100%);
  margin: 0 auto;
  max-width: 100%;
  padding: 0 20px;
  box-sizing: border-box;
  display: flex;
  flex-direction: column;
  margin-top: 20px;
}

.hero {
  margin-bottom: 20px;
}

.eyebrow {
  margin: 0 0 10px;
  text-transform: uppercase;
  letter-spacing: 0.16em;
  color: #4f46e5;
  font-size: 0.75rem;
}

h1 {
  margin: 0;
  font-size: clamp(2rem, 4vw, 4rem);
  line-height: 1;
  max-width: 14ch;
}

.lede {
  margin: 12px 0 0;
  max-width: 65ch;
  color: #475569;
  line-height: 1.7;
}

.panel {
  background: #fff;
  border: 1px solid #dbe2f0;
  border-radius: 20px;
  padding: 20px;
  box-shadow: 0 18px 50px rgba(15, 23, 42, 0.08);
}

.grid {
  margin-top: 18px;
  display: grid;
  grid-template-columns: 1.15fr 0.85fr;
  gap: 18px;
}

.field {
  display: grid;
  gap: 8px;
}

label {
  font-size: 0.9rem;
  color: #334155;
}

textarea,
input,
select {
  width: 100%;
  box-sizing: border-box;
  border: 1px solid #cbd5e1;
  border-radius: 14px;
  background: #fff;
  color: #0f172a;
  padding: 14px 16px;
  outline: none;
}

textarea:focus,
input:focus,
select:focus {
  border-color: #6366f1;
  box-shadow: 0 0 0 4px rgba(99, 102, 241, 0.12);
}

.actions {
  display: flex;
  flex-wrap: wrap;
  gap: 12px;
  align-items: center;
  margin-top: 16px;
}

.primary {
  border: 0;
  border-radius: 999px;
  padding: 12px 18px;
  background: #111827;
  color: #fff;
  font-weight: 700;
  cursor: pointer;
}

.primary:disabled {
  opacity: 0.65;
  cursor: progress;
}

.secondary {
  border: 1px solid #cbd5e1;
  border-radius: 999px;
  padding: 11px 16px;
  background: #fff;
  color: #334155;
  font-weight: 600;
  cursor: pointer;
}

.badge {
  display: inline-flex;
  align-items: center;
  border-radius: 999px;
  padding: 5px 12px;
  font-size: 0.8rem;
  font-weight: 600;
  background: #f1f5f9;
  color: #334155;
}

.badge[data-state="available"] {
  background: #dcfce7;
  color: #166534;
}

.badge[data-state="downloadable"],
.badge[data-state="downloading"] {
  background: #fef3c7;
  color: #92400e;
}

.hint {
  margin: 10px 0 0;
  font-size: 0.85rem;
  color: #64748b;
  line-height: 1.5;
}

.status {
  color: #64748b;
  font-size: 0.95rem;
}

.results,
.list {
  display: grid;
  gap: 12px;
  margin-top: 18px;
}

.card {
  border: 1px solid #e2e8f0;
  border-radius: 16px;
  padding: 14px 16px;
  background: #f8fafc;
}

.card-row {
  display: flex;
  justify-content: space-between;
  gap: 12px;
  align-items: center;
}

.card-row + .card-row {
  margin-top: 8px;
}

.card p {
  margin: 8px 0 0;
  color: #15191f;
  line-height: 1.6;
  overflow-wrap: anywhere;
  font-weight: bold;
}

h2 {
  margin: 0;
  font-size: 1.05rem;
}

@media (max-width: 900px) {
  .grid {
    grid-template-columns: 1fr;
  }
}
</style>
