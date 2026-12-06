/**
 * Shared-prefix decision adapter.
 *
 * Runs a manifest-directory export — `manifest.json` + `tokenizer.json` +
 * `model.onnx` — as a decision model. That wire format shares one prompt prefix
 * across a set of short candidate documents and scores them with one forward
 * pass returning `logits` of shape `[documents, tasks]`.
 */

import type {
  DecisionAnswer,
  DecisionAnswers,
  DecisionAnswersFor,
  DecisionDecideOptions,
  DecisionModelAdapter,
  DecisionModelLoadOptions,
  DecisionNoulQuestion,
  DecisionQuestion,
  DecisionQuestionMap,
  DecisionRequest,
  DecisionResult,
  DecisionUsage,
} from "../types"
import {
  fetchCachedRemoteBytes,
  fetchCachedRemoteText,
  resolveIntegrityPin,
  verifySha256Integrity,
} from "./decision-cache"
import { argmax, entropyConfidence, softmax } from "./decision-math"
import {
  DEFAULT_TEXT_FETCH_TIMEOUT_MS,
  DEFAULT_WEIGHTS_FETCH_TIMEOUT_MS,
  loadOnnxRuntime,
  type OrtLike,
  type OrtSession,
  releaseOrtSession,
  throwIfAborted,
} from "./decision-ort"
import { assertSafeRelativePath, isHfId, isHttpUrl, resolveDecisionSource } from "./decision-source"
import { assertDecisionQuestions, assertDecisionState } from "./decision-validate"

/** The subset of the manifest-directory `manifest.json` this adapter reads. */
export interface SharedPrefixManifest {
  /** Logit column name per index; the request's question id selects one. */
  tasks: string[]
  model_file?: string
  model_bytes?: number
  /** Prefix length, excluding the `[cls]`/`[sep]` pair. */
  query_length?: number
  /** Per-candidate document budget. */
  document_length?: number
  cls_token_id?: number
  sep_token_id?: number
  pad_token_id?: number
}

/** The `Tokenizer` shape of `@huggingface/tokenizers` that this adapter uses. */
interface TokenizerLike {
  encode(text: string, options?: { add_special_tokens?: boolean }): { ids: number[] }
}

/** The manifest token-id fields, under the names the browser export uses. */
interface SharedPrefixManifestWithTokenIds extends SharedPrefixManifest {
  cls_id?: number
  sep_id?: number
  pad_id?: number
}

export interface DecisionSharedPrefixAdapterOptions extends DecisionModelLoadOptions {
  /** Injectable fetch, so hosts can add auth, proxy or caching. */
  fetch?: typeof globalThis.fetch
  /**
   * Token ids for a piece of text. Defaults to the model directory's own
   * `tokenizer.json`, loaded through `@huggingface/tokenizers`.
   */
  encode?: (text: string) => Promise<number[]>
}

/** Defaults matching the reference browser export. */
const DEFAULT_QUERY_LENGTH = 512
const DEFAULT_DOCUMENT_LENGTH = 128
const MAX_MANIFEST_TOKENS = 65_536
const MAX_BATCH_CELLS = 1048576

interface ModelLocation {
  baseUrl: string | null
  dir: string | null
  modelFile?: string
}

function resolveLocation(source: string, revision?: string, subdir = "onnx"): ModelLocation {
  const safeSubdir = subdir ? assertSafeRelativePath(subdir.replace(/^\/+|\/+$/g, ""), "subdir") : "onnx"
  const base = isHfId(source)
    ? `${resolveDecisionSource(source, { revision }).replace(/\/+$/, "")}/${safeSubdir}/`
    : resolveDecisionSource(source, { revision })
  if (isHttpUrl(base)) {
    const name = base.split("/").pop()!
    const modelFile = /\.onnx([?#].*)?$/i.test(name) ? name.replace(/[?#].*$/, "") : undefined
    return {
      baseUrl: `${base.replace(/\/[^/]*$/, "").replace(/\/+$/, "")}/`,
      dir: null,
      ...(modelFile ? { modelFile } : {}),
    }
  }
  const isModelFile = /\.onnx([?#].*)?$/i.test(base)
  return {
    baseUrl: null,
    dir: isModelFile ? base.slice(0, Math.max(0, base.lastIndexOf("/"))) : base.replace(/[/\\]+$/, ""),
    ...(isModelFile ? { modelFile: base.slice(base.lastIndexOf("/") + 1) } : {}),
  }
}

function modelFileName(location: ModelLocation, manifest: SharedPrefixManifest) {
  const candidate = location.modelFile ?? manifest.model_file ?? "model.onnx"
  return assertSafeRelativePath(candidate, "manifest model_file")
}

async function resolveLocalFilePath(dir: string, name: string): Promise<string> {
  const safeName = assertSafeRelativePath(name, "asset path")
  const { resolve, sep } = await import(/* @vite-ignore */ "node:path")
  const baseDir = resolve(dir)
  const target = resolve(baseDir, safeName)
  if (target !== baseDir && !target.startsWith(`${baseDir}${sep}`)) {
    throw new Error(`Shared-prefix decision model: path "${name}" escapes model directory "${dir}".`)
  }
  return target
}

function resolveRemoteAssetUrl(baseUrl: string, name: string): string {
  const safeName = assertSafeRelativePath(name, "asset path")
  const base = new URL(baseUrl)
  const target = new URL(safeName, base)
  if (target.origin !== base.origin || !target.pathname.startsWith(base.pathname)) {
    throw new Error(`Shared-prefix decision model: asset "${name}" escapes base URL "${baseUrl}".`)
  }
  return target.href
}

async function readText(
  location: ModelLocation,
  name: string,
  options: Pick<DecisionSharedPrefixAdapterOptions, "fetch" | "cache" | "cacheDir" | "integrity">,
) {
  if (location.dir) {
    const [targetPath, { readFile }] = await Promise.all([
      resolveLocalFilePath(location.dir, name),
      import(/* @vite-ignore */ "node:fs/promises"),
    ])
    const raw = await readFile(targetPath)
    const bytes = new Uint8Array(raw.buffer, raw.byteOffset, raw.byteLength)
    const pin = resolveIntegrityPin(options.integrity, name, false)
    if (pin) await verifySha256Integrity(bytes, pin, targetPath)
    return new TextDecoder().decode(bytes)
  }
  const url = resolveRemoteAssetUrl(location.baseUrl!, name)
  return fetchCachedRemoteText({
    url,
    assetName: name,
    isPrimaryModel: false,
    cache: options.cache,
    cacheDir: options.cacheDir,
    integrity: options.integrity,
    fetchImpl: options.fetch,
    timeoutMs: DEFAULT_TEXT_FETCH_TIMEOUT_MS,
    context: "Shared-prefix decision model",
  })
}

async function readBytes(
  location: ModelLocation,
  name: string,
  options: Pick<DecisionSharedPrefixAdapterOptions, "fetch" | "cache" | "cacheDir" | "integrity">,
  isPrimaryModel = true,
) {
  if (location.dir) {
    const [targetPath, { readFile }] = await Promise.all([
      resolveLocalFilePath(location.dir, name),
      import(/* @vite-ignore */ "node:fs/promises"),
    ])
    const buffer = await readFile(targetPath)
    const bytes = new Uint8Array(buffer.buffer, buffer.byteOffset, buffer.byteLength)
    const pin = resolveIntegrityPin(options.integrity, name, isPrimaryModel)
    if (pin) await verifySha256Integrity(bytes, pin, targetPath)
    return bytes
  }
  const url = resolveRemoteAssetUrl(location.baseUrl!, name)
  return fetchCachedRemoteBytes({
    url,
    assetName: name,
    isPrimaryModel,
    cache: options.cache,
    cacheDir: options.cacheDir,
    integrity: options.integrity,
    fetchImpl: options.fetch,
    timeoutMs: DEFAULT_WEIGHTS_FETCH_TIMEOUT_MS,
    context: "Shared-prefix decision model",
  })
}

async function createDirectoryEncoder(
  location: ModelLocation,
  options: Pick<DecisionSharedPrefixAdapterOptions, "fetch" | "cache" | "cacheDir" | "integrity">,
): Promise<(text: string) => Promise<number[]>> {
  const [json, config, tokenizersModule] = await Promise.all([
    readText(location, "tokenizer.json", options).catch((cause: Error) => {
      throw new Error(
        `Shared-prefix decision model: could not read tokenizer.json next to the manifest (${cause.message}). `
        + "Pass an `encode` function when the tokenizer lives elsewhere.",
        { cause },
      )
    }),
    readText(location, "tokenizer_config.json", options).catch(() => "{}"),
    // @ts-ignore — optional peer dependency; may be absent from the consumer's install.
    import(/* @vite-ignore */ "@huggingface/tokenizers").catch((cause: unknown) => {
      throw new Error(
        "Shared-prefix decision models need the optional peer dependency `@huggingface/tokenizers`. "
        + "Install it, or pass an `encode` function returning token ids.",
        { cause },
      )
    }) as Promise<{ Tokenizer?: new (json: object, config?: object) => TokenizerLike }>,
  ])

  const Tokenizer = tokenizersModule?.Tokenizer
  if (!Tokenizer) {
    throw new Error(
      "`@huggingface/tokenizers` loaded without exporting `Tokenizer`. Pass an `encode` function instead.",
    )
  }

  const tokenizer = new Tokenizer(JSON.parse(json), JSON.parse(config))
  return async (text: string) => tokenizer.encode(text, { add_special_tokens: false }).ids
}

interface Prefix {
  ids: number[]
  dropped: number
}

interface PrefixMarkers {
  cls: number
  sep: number
  instructionMarker: number[]
  stateMarker: number[]
  newline: number[]
}

function renderPrefixFromTokens(options: {
  markers: PrefixMarkers
  instructionIds: number[]
  stateIds: number[]
  budget: number
}): Prefix {
  const { markers, instructionIds, stateIds, budget } = options
  const bodyBudget = Math.max(
    0,
    budget - 2 - markers.instructionMarker.length - markers.stateMarker.length - markers.newline.length,
  )
  let keptInstruction = Math.min(instructionIds.length, Math.ceil(bodyBudget / 2))
  let keptState = Math.min(stateIds.length, Math.floor(bodyBudget / 2))
  keptInstruction += Math.min(
    instructionIds.length - keptInstruction,
    bodyBudget - keptInstruction - keptState,
  )
  keptState += Math.min(stateIds.length - keptState, bodyBudget - keptInstruction - keptState)
  const dropped = instructionIds.length + stateIds.length - keptInstruction - keptState

  return {
    ids: [
      markers.cls,
      ...markers.instructionMarker,
      ...instructionIds.slice(0, keptInstruction),
      ...markers.newline,
      ...markers.stateMarker,
      ...stateIds.slice(0, keptState),
      markers.sep,
    ],
    dropped,
  }
}

function candidateDocument(id: string, description: string) {
  return `Candidate: ${id}: ${description}`
}

const DEFAULT_NOUL_YES = "Yes, the condition in the question holds."
const DEFAULT_NOUL_NO = "No, the condition in the question does not hold."

function noulMeanings(question: DecisionNoulQuestion): { yes: string, no: string } {
  const criteria = question.criteria ?? {}
  return {
    yes: criteria.true ?? criteria.yes ?? DEFAULT_NOUL_YES,
    no: criteria.false ?? criteria.no ?? DEFAULT_NOUL_NO,
  }
}

function buildAnswer(
  questionId: string,
  question: DecisionQuestion,
  candidates: { id: string, document: string }[],
  logits: number[],
): DecisionAnswer {
  if (logits.length !== candidates.length) {
    throw new Error(
      `Decision question "${questionId}" declared ${candidates.length} candidates but the model returned ${logits.length} rows.`,
    )
  }
  const probabilities = softmax(logits)
  const byId = Object.fromEntries(candidates.map((c, index) => [c.id, probabilities[index] ?? 0]))
  const confidence = entropyConfidence(probabilities)

  if (question.type === "choice") {
    const options = Object.keys(question.criteria)
    if (options.length !== candidates.length) {
      throw new Error(
        `Decision question "${questionId}" declares ${options.length} options but the model scored ${candidates.length} candidates.`,
      )
    }
    const winner = argmax(probabilities)
    return {
      type: "choice",
      choice: options[winner] ?? "",
      probabilities: byId,
      confidence,
    }
  }

  if (question.type === "score") {
    const levels = question.criteria
    if (levels.length !== candidates.length) {
      throw new Error(
        `Decision question "${questionId}" declares ${levels.length} levels but the model scored ${candidates.length} candidates.`,
      )
    }
    const seen = new Set<string>()
    for (const level of levels) {
      if (!Number.isFinite(Number(level))) {
        throw new Error(
          `Decision question "${questionId}" level "${level}" is not a finite number, so no expected value exists.`,
        )
      }
      if (seen.has(level)) {
        throw new Error(
          `Decision question "${questionId}" repeats level "${level}"; distinct levels are required.`,
        )
      }
      seen.add(level)
    }
    const score = levels.reduce((sum, level, index) => sum + (probabilities[index] ?? 0) * Number(level), 0)
    return {
      type: "score",
      score,
      probabilities: byId,
      confidence,
      legend: Object.fromEntries(levels.map((level, index) => [String(index), level])),
    }
  }

  const probability = probabilities[0] ?? 0
  return { type: "noul", noul: probability, probabilities: byId, confidence }
}

/**
 * Runs a shared-prefix decision model: one shared prompt prefix per question, one short
 * document per candidate, all candidates in a single batched forward pass.
 */
export async function createDecisionSharedPrefixAdapter(
  options: DecisionSharedPrefixAdapterOptions,
): Promise<DecisionModelAdapter> {
  const location = resolveLocation(options.source, options.revision, options.subdir)
  const manifest = await loadManifest(location, options)

  const [encode, ort, weights] = await Promise.all([
    options.encode ? Promise.resolve(options.encode) : createDirectoryEncoder(location, options),
    loadOnnxRuntime(),
    readBytes(location, modelFileName(location, manifest), options, true),
  ])

  const cls = manifest.cls_token_id ?? manifest.cls_id ?? 0
  const sep = manifest.sep_token_id ?? manifest.sep_id ?? 0
  const pad = manifest.pad_token_id ?? manifest.pad_id ?? 0

  const [session, instructionMarker, stateMarker, newline] = await Promise.all([
    ort.InferenceSession.create(weights, {
      executionProviders: ["cpu"],
      ...options.sessionOptions,
    }),
    encode("Instruction: "),
    encode("State: "),
    encode("\n"),
  ])

  const markers: PrefixMarkers = { cls, sep, instructionMarker, stateMarker, newline }
  const queryLength = clampPositiveInt(options.maxTokens ?? manifest.query_length ?? DEFAULT_QUERY_LENGTH, DEFAULT_QUERY_LENGTH)
  const documentLength = clampPositiveInt(manifest.document_length ?? DEFAULT_DOCUMENT_LENGTH, DEFAULT_DOCUMENT_LENGTH)
  let disposed = false

  return {
    async decide<const TQuestions extends DecisionQuestionMap>(
      request: DecisionRequest<TQuestions>,
      decideOptions?: DecisionDecideOptions,
    ): Promise<DecisionResult<TQuestions>> {
      throwIfAborted(decideOptions?.signal)
      assertDecisionState(request.state)
      assertDecisionQuestions(request.questions)

      const rawState = request.state
      const answers: DecisionAnswers = {}
      let dropped = 0
      let stateTokens = 0
      const encodedStateCache = new Map<string, number[]>()
      let plainStateJson: string | undefined

      for (const [questionId, question] of Object.entries(request.questions)) {
        throwIfAborted(decideOptions?.signal)
        const taskColumn = manifest.tasks.indexOf(question.type)
        if (taskColumn < 0) {
          throw new Error(
            `Decision model "${options.source}" does not support "${question.type}" questions. `
            + "Manifest tasks: " + manifest.tasks.join(", "),
          )
        }

        const state = question.type === "noul"
          ? JSON.stringify({ noul: noulMeanings(question), state: rawState })
          : (plainStateJson ??= JSON.stringify(rawState))

        const cachedStateIds = encodedStateCache.get(state)
        const [instructionIds, stateIds] = await Promise.all([
          encode(question.instructions),
          cachedStateIds ? Promise.resolve(cachedStateIds) : encode(state),
        ])
        if (!cachedStateIds) encodedStateCache.set(state, stateIds)

        const prefix = renderPrefixFromTokens({
          markers,
          instructionIds,
          stateIds,
          budget: queryLength,
        })
        dropped += prefix.dropped
        stateTokens = Math.max(stateTokens, prefix.ids.length)

        const candidates = buildCandidates(question)
        const documents = await Promise.all(
          candidates.map(async candidate => [
            ...(await encode(candidate.document)).slice(0, Math.max(0, documentLength - 1)),
            sep,
          ]),
        )
        const logits = await scoreDocuments(ort, session, prefix.ids, documents, pad)

        answers[questionId] = buildAnswer(
          questionId,
          question,
          candidates,
          logits.map(row => row[taskColumn] ?? 0),
        )
      }

      throwIfAborted(decideOptions?.signal)

      const usage: DecisionUsage = {
        stateTokens,
        ...(dropped > 0 ? { truncated: true } : {}),
      }
      return { answers: answers as DecisionAnswersFor<TQuestions>, usage }
    },

    async dispose() {
      if (disposed) return
      disposed = true
      await releaseOrtSession(session)
    },
  }
}

function clampPositiveInt(value: number, fallback: number): number {
  if (!Number.isFinite(value) || value < 1) return fallback
  return Math.min(MAX_MANIFEST_TOKENS, Math.floor(value))
}

async function loadManifest(location: ModelLocation, options: DecisionSharedPrefixAdapterOptions) {
  const raw = await readText(location, "manifest.json", options).catch((cause: Error) => {
    const where = location.baseUrl ?? location.dir ?? options.source
    throw new Error(
      `Shared-prefix decision model: no manifest.json under "${where}" (${cause.message}). `
      + "Point `source` at a manifest directory, or a Hugging Face id such as "
      + "`my-org/my-decision-model`.",
      { cause },
    )
  })
  const parsed = JSON.parse(raw) as SharedPrefixManifestWithTokenIds
  if (!parsed || typeof parsed !== "object" || !Array.isArray(parsed.tasks) || parsed.tasks.length === 0) {
    throw new Error(
      "Shared-prefix decision model: manifest.json declares no `tasks`, so no logit column can be resolved.",
    )
  }
  if (parsed.tasks.some(task => typeof task !== "string" || !task.trim())) {
    throw new Error(
      "Shared-prefix decision model: manifest.json contains an invalid entry in `tasks`.",
    )
  }
  return parsed
}

function buildCandidates(question: DecisionQuestion) {
  if (question.type === "choice") {
    return Object.entries(question.criteria).map(([id, description]) => ({
      id,
      document: candidateDocument(id, description),
    }))
  }
  if (question.type === "score") {
    return question.criteria.map((level, index) => ({
      id: String(index),
      document: candidateDocument(String(index), level),
    }))
  }
  const meanings = noulMeanings(question)
  return [
    { id: "true", document: candidateDocument("true", meanings.yes) },
    { id: "false", document: candidateDocument("false", meanings.no) },
  ]
}

async function scoreDocuments(
  ort: OrtLike,
  session: OrtSession,
  prefixIds: number[],
  documents: number[][],
  pad: number,
): Promise<number[][]> {
  const width = Math.max(...documents.map(document => document.length))
  const perRow = prefixIds.length + width
  const batchSize = Math.max(1, Math.floor(MAX_BATCH_CELLS / Math.max(1, perRow)))
  const rows: number[][] = []

  const prefix = BigInt64Array.from(prefixIds, id => BigInt(id))
  const prefixMask = new Uint8Array(prefixIds.length).fill(1)
  const prefixTensor = new ort.Tensor("int64", prefix, [1, prefixIds.length])
  const prefixMaskTensor = new ort.Tensor("bool", prefixMask, [1, prefixIds.length])

  for (let start = 0; start < documents.length; start += batchSize) {
    const chunk = documents.slice(start, start + batchSize)
    const docIds = new BigInt64Array(chunk.length * width)
    const docMask = new Uint8Array(chunk.length * width)
    const owners = new BigInt64Array(chunk.length)

    chunk.forEach((document, row) => {
      const offset = row * width
      for (let i = 0; i < document.length; i += 1) docIds[offset + i] = BigInt(document[i]!)
      docMask.fill(1, offset, offset + document.length)
      for (let i = document.length; i < width; i += 1) docIds[offset + i] = BigInt(pad)
    })

    const outputs = await session.run({
      prefix_ids: prefixTensor,
      prefix_mask: prefixMaskTensor,
      doc_ids: new ort.Tensor("int64", docIds, [chunk.length, width]),
      doc_mask: new ort.Tensor("bool", docMask, [chunk.length, width]),
      owners: new ort.Tensor("int64", owners, [chunk.length]),
    })

    const tensor = outputs.logits ?? Object.values(outputs)[0]
    if (!tensor) throw new Error("Shared-prefix decision model produced no logits output.")
    const dims = tensor.dims ?? tensor.shape ?? []
    const tasks = dims.length >= 2 ? Number(dims[1]) : 1
    const count = dims.length >= 2 ? Number(dims[0]) : documents.length
    for (let row = 0; row < count; row += 1) {
      const values: number[] = []
      for (let task = 0; task < tasks; task += 1) values.push(Number(tensor.data[row * tasks + task] ?? 0))
      rows.push(values)
    }
  }

  return rows
}
