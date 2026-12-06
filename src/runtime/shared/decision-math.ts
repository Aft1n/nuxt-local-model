/**
 * Pure numerical utilities shared by decision adapters. Kept in a standalone
 * zero-dependency module so tree-shaking drops unused adapters cleanly.
 */

/**
 * Map non-finite logits (NaN/±Inf from a bad head) to 0 — the neutral member of
 * a softmax — so probabilities, confidence and score stay finite.
 */
export function sanitizeLogits(values: number[]): number[] {
  return values.map(value => (Number.isFinite(value) ? value : 0))
}

/** Numerically stable softmax over sanitized logits. */
export function softmax(values: number[]): number[] {
  if (values.length === 0) return values
  const finite = sanitizeLogits(values)
  let max = finite[0]!
  for (let i = 1; i < finite.length; i += 1) {
    if (finite[i]! > max) max = finite[i]!
  }
  const exps = finite.map(value => Math.exp(value - max))
  let total = 0
  for (let i = 0; i < exps.length; i += 1) {
    total += exps[i]!
  }
  return total === 0
    ? finite.map(() => 1 / finite.length)
    : exps.map(value => value / total)
}

/** Argmax over a flat vector. */
export function argmax(values: number[]): number {
  let best = 0
  for (let i = 1; i < values.length; i += 1) {
    if ((values[i] ?? -Infinity) > (values[best] ?? -Infinity)) best = i
  }
  return best
}

/**
 * Distribution concentration, `1 - H(p) / ln(N)`, where `H(p) = -Σ pᵢ ln pᵢ`.
 * Zero means uniform probabilities, values near 1 mean one candidate dominates.
 * It measures how concentrated a distribution is, not calibrated correctness.
 *
 * Edge cases: fewer than two candidates is trivially certain (1); a zero
 * probability contributes `0 * ln 0 = 0` so the term is skipped rather than
 * producing NaN; the result is clamped to `[0, 1]`.
 */
export function entropyConfidence(probabilities: number[]): number {
  const n = probabilities.length
  if (n < 2) return 1

  let entropy = 0
  for (const p of probabilities) {
    if (p > 0) entropy -= p * Math.log(p)
  }

  const maxEntropy = Math.log(n)
  if (maxEntropy === 0) return 1
  return Math.min(1, Math.max(0, 1 - entropy / maxEntropy))
}
