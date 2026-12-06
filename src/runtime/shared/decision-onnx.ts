import type {
  DecisionAnswer,
  DecisionAnswers,
  DecisionAnswersFor,
  DecisionDecideOptions,
  DecisionModelAdapter,
  DecisionModelLoadOptions,
  DecisionQuestion,
  DecisionQuestionMap,
  DecisionRequest,
  DecisionResult,
  DecisionUsage,
} from "../types"
import { fetchCachedRemoteBytes } from "./decision-cache"
import { argmax, entropyConfidence, sanitizeLogits, softmax } from "./decision-math"
import {
  DEFAULT_WEIGHTS_FETCH_TIMEOUT_MS,
  loadOnnxRuntime,
  type OrtTensor,
  releaseOrtSession,
  throwIfAborted,
} from "./decision-ort"
import { isHttpUrl } from "./decision-source"
import { assertDecisionQuestions, assertDecisionState } from "./decision-validate"

export { entropyConfidence }

/** Everything a tokenizer hands back; `input_ids` is the only required field. */
export interface DecisionEncodedInput {
  input_ids: unknown
  attention_mask?: unknown
  token_type_ids?: unknown
}

export interface DecisionOnnxAdapterOptions extends DecisionModelLoadOptions {
  /**
   * Tokenizer used to encode the state and question text. Decision models are
   * text encoders, so raw bytes cannot be fed to the session directly; supply a
   * `@huggingface/transformers` tokenizer here.
   */
  encode: (text: string) => Promise<DecisionEncodedInput>
  /**
   * Maps a session output name to the question id it answers. Replaces the
   * default resolution chain entirely, for graphs whose conventions are too
   * unusual to describe declaratively.
   */
  resolveOutput?: (outputName: string) => string | undefined
}

function toArray(data: ArrayLike<number> | number[]) {
  return Array.isArray(data) ? data : Array.from(data)
}

/**
 * Flatten a decision-head tensor down to one logit per class/option.
 */
function lastAxisValues(tensor: OrtTensor): number[] {
  const flat = toArray(tensor.data)
  const dims = tensor.dims ?? tensor.shape
  if (!dims || dims.length <= 1) return flat

  const width = dims[dims.length - 1] ?? 0
  if (width <= 0 || flat.length < width) return flat
  return flat.slice(flat.length - width)
}

/**
 * Fit a model head to the answer space the question declared.
 */
function projectLogits(logits: number[], declared: number): number[] {
  if (declared <= 0) return []
  if (logits.length >= declared) return logits.slice(0, declared)
  return [...logits, ...Array.from<number>({ length: declared - logits.length }).fill(0)]
}

/** How many declared options/levels a question asks the model to choose from. */
function declaredCount(question: DecisionQuestion): number {
  if (question.type === "choice") return Object.keys(question.criteria).length
  if (question.type === "score") return question.criteria.length
  return 1
}

function answerFromLogits(
  question: DecisionQuestion,
  logits: number[],
): DecisionAnswer {
  const fitted = sanitizeLogits(projectLogits(logits, declaredCount(question)))

  if (question.type === "choice") {
    const options = Object.keys(question.criteria)
    const normalized = softmax(options.map((_, index) => fitted[index] ?? 0))
    const winner = argmax(normalized)

    return {
      type: "choice",
      choice: options[winner] ?? "",
      probabilities: Object.fromEntries(options.map((option, index) => [option, normalized[index] ?? 0])),
      confidence: entropyConfidence(normalized),
    }
  }

  if (question.type === "score") {
    const levels = question.criteria
    const normalized = softmax(levels.map((_, index) => fitted[index] ?? 0))
    const legend = Object.fromEntries(levels.map((level, index) => [String(index), level]))

    return {
      type: "score",
      score: normalized.reduce((sum, probability, index) => sum + probability * index, 0),
      probabilities: Object.fromEntries(levels.map((_, index) => [String(index), normalized[index] ?? 0])),
      confidence: entropyConfidence(normalized),
      legend,
    }
  }

  // noul: a single logit turned into a probability.
  const probability = 1 / (1 + Math.exp(-(fitted[0] ?? 0)))
  return { type: "noul", noul: probability }
}

/**
 * Resolve a session output name to a question id.
 */
function resolveOutputId(
  outputName: string,
  questionIds: string[],
  outputMap: Record<string, string> | undefined,
): string | undefined {
  if (questionIds.includes(outputName)) return outputName
  const mapped = outputMap?.[outputName]
  if (mapped && questionIds.includes(mapped)) return mapped
  return undefined
}

/** Token count of the encoded state, when the tokenizer exposes a shape. */
function tokenCount(encoded: DecisionEncodedInput): number | undefined {
  const ids = encoded.input_ids
  if (!ids || typeof ids !== "object") return undefined
  const dims = "dims" in ids ? ids.dims : "shape" in ids ? ids.shape : undefined
  if (!Array.isArray(dims) || dims.length === 0) return undefined
  const last = dims[dims.length - 1]
  return typeof last === "number" ? last : undefined
}

/**
 * Download a remote `.onnx` model (with optional disk/browser caching and
 * SHA-256 verification), or return `undefined` when `source` is a local path
 * that ONNX Runtime opens itself.
 */
async function loadModelBytes(
  options: DecisionOnnxAdapterOptions,
): Promise<Uint8Array | undefined> {
  const { source } = options
  if (!isHttpUrl(source) || !/\.onnx(\?.*)?$/i.test(source)) {
    return undefined
  }
  const assetName = source.split("?")[0]?.split("/").pop() || "model.onnx"
  return fetchCachedRemoteBytes({
    url: source,
    assetName,
    isPrimaryModel: true,
    cache: options.cache,
    cacheDir: options.cacheDir,
    integrity: options.integrity,
    fetchImpl: options.fetch,
    timeoutMs: DEFAULT_WEIGHTS_FETCH_TIMEOUT_MS,
    context: "Decision model",
  })
}

/**
 * Default adapter: runs a single-graph encoder + decision head
 * (`input_ids` in, one flat logit tensor per question out).
 */
export async function createDecisionOnnxAdapter(
  options: DecisionOnnxAdapterOptions,
): Promise<DecisionModelAdapter> {
  const [ort, modelBytes] = await Promise.all([
    loadOnnxRuntime(),
    loadModelBytes(options),
  ])

  const sessionOptions = {
    executionProviders: ["cpu"],
    ...options.sessionOptions,
  }

  const session = modelBytes
    ? await ort.InferenceSession.create(modelBytes, sessionOptions)
    : await ort.InferenceSession.create(options.source, sessionOptions)
  let disposed = false

  return {
    async decide<const TQuestions extends DecisionQuestionMap>(
      request: DecisionRequest<TQuestions>,
      decideOptions?: DecisionDecideOptions,
    ): Promise<DecisionResult<TQuestions>> {
      throwIfAborted(decideOptions?.signal)
      assertDecisionState(request.state)
      assertDecisionQuestions(request.questions)

      const state = typeof request.state === "string"
        ? request.state
        : JSON.stringify(request.state)

      const encoded = await options.encode(state)
      const outputs = await session.run({
        input_ids: encoded.input_ids,
        ...(encoded.attention_mask ? { attention_mask: encoded.attention_mask } : {}),
        ...(encoded.token_type_ids ? { token_type_ids: encoded.token_type_ids } : {}),
      })
      throwIfAborted(decideOptions?.signal)

      const questionIds = Object.keys(request.questions)
      const outputNames = Object.keys(outputs)
      const singlePair = outputNames.length === 1 && questionIds.length === 1
      const resolve = options.resolveOutput
        ?? ((outputName: string) => resolveOutputId(outputName, questionIds, options.outputMap))
      const answers: DecisionAnswers = {}

      for (const [outputName, tensor] of Object.entries(outputs)) {
        const mapped = resolve(outputName)
        const questionId = mapped && request.questions[mapped]
          ? mapped
          : singlePair
            ? questionIds[0]
            : undefined
        if (!questionId) continue
        const question = request.questions[questionId]
        if (!question) continue
        answers[questionId] = answerFromLogits(question, lastAxisValues(tensor))
      }

      if (questionIds.length > 0 && Object.keys(answers).length === 0) {
        const available = outputNames.length > 0
          ? outputNames.map(name => `"${name}"`).join(", ")
          : "(none)"
        throw new Error(
          `Decision model "${options.source}" produced no answer for any question. `
          + `Session output names: ${available}. `
          + `Requested question ids: ${questionIds.map(id => `"${id}"`).join(", ")}. `
          + `Map them with "outputMap" in the decision model definition.`,
        )
      }

      const stateTokens = tokenCount(encoded)
      const truncated = stateTokens !== undefined
        && options.maxTokens !== undefined
        && stateTokens >= options.maxTokens
      const usage: DecisionUsage = {
        ...(stateTokens === undefined ? {} : { stateTokens }),
        ...(truncated ? { truncated: true } : {}),
      }

      const typedAnswers = answers as DecisionAnswersFor<TQuestions>
      return Object.keys(usage).length > 0
        ? { answers: typedAnswers, usage }
        : { answers: typedAnswers }
    },
    async dispose() {
      if (disposed) return
      disposed = true
      await releaseOrtSession(session)
    },
  }
}
