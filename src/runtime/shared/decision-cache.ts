import { fetchRemoteAsset } from "./decision-ort"
import { assertSafeRelativePath } from "./decision-source"

const BROWSER_CACHE_NAME = "nuxt-local-model-decisions-v1"
const SHA256_PREFIX = "sha256-"

/**
 * Resolve which integrity pin applies to a given asset filename.
 * String integrity pins apply only to the primary model file (`.onnx`).
 */
export function resolveIntegrityPin(
  integrity: string | Record<string, string> | undefined,
  assetName: string,
  isPrimaryModel: boolean,
): string | undefined {
  if (!integrity) return undefined
  if (typeof integrity === "string") {
    return isPrimaryModel ? integrity : undefined
  }
  return integrity[assetName]
}

function bytesToHex(bytes: Uint8Array): string {
  let hex = ""
  for (let i = 0; i < bytes.length; i += 1) {
    hex += bytes[i]!.toString(16).padStart(2, "0")
  }
  return hex
}

function bytesToBase64(bytes: Uint8Array): string {
  if (typeof Buffer !== "undefined") {
    return Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength).toString("base64")
  }
  let binary = ""
  for (let i = 0; i < bytes.length; i += 1) {
    binary += String.fromCharCode(bytes[i]!)
  }
  return btoa(binary)
}

/**
 * Verify SHA-256 digest of `bytes` against `"sha256-<hex>"` or `"sha256-<base64>"`.
 */
export async function verifySha256Integrity(
  bytes: Uint8Array,
  expected: string,
  label: string,
): Promise<void> {
  const trimmed = expected.trim()
  if (!trimmed.toLowerCase().startsWith(SHA256_PREFIX)) {
    throw new Error(`Invalid integrity pin for ${label}: expected "sha256-<hex|base64>", received "${expected}".`)
  }
  const digestSpec = trimmed.slice(SHA256_PREFIX.length)
  if (!digestSpec) {
    throw new Error(`Invalid integrity pin for ${label}: empty SHA-256 digest.`)
  }

  const subtle = globalThis.crypto?.subtle
  if (!subtle || typeof subtle.digest !== "function") {
    throw new Error(`Cannot verify SHA-256 integrity for ${label}: Web Crypto API is unavailable.`)
  }

  // Copy into a standalone ArrayBuffer-backed view so SharedArrayBuffer / offset views pass WebCrypto cleanly.
  const view = new Uint8Array(bytes)
  const digestBuffer = await subtle.digest("SHA-256", view)
  const digestBytes = new Uint8Array(digestBuffer)
  const actualHex = bytesToHex(digestBytes)
  const actualBase64 = bytesToBase64(digestBytes)

  const matchesHex = /^[0-9a-f]{64}$/i.test(digestSpec) && digestSpec.toLowerCase() === actualHex
  const matchesBase64 = digestSpec === actualBase64

  if (!matchesHex && !matchesBase64) {
    throw new Error(
      `SHA-256 integrity mismatch for ${label}: expected ${trimmed}, got sha256-${actualHex}.`,
    )
  }
}

async function hashCacheKey(input: string): Promise<string> {
  const encoded = new TextEncoder().encode(input)
  const subtle = globalThis.crypto?.subtle
  if (subtle && typeof subtle.digest === "function") {
    const digest = await subtle.digest("SHA-256", encoded)
    return bytesToHex(new Uint8Array(digest)).slice(0, 24)
  }
  let hash = 0x811c9dc5
  for (let i = 0; i < encoded.length; i += 1) {
    hash ^= encoded[i]!
    hash = Math.imul(hash, 0x01000193)
  }
  return (hash >>> 0).toString(16).padStart(8, "0")
}

async function resolveDiskCachePath(cacheDir: string, url: string, assetName: string): Promise<string> {
  const [{ resolve, sep }, keyHash] = await Promise.all([
    import(/* @vite-ignore */ "node:path"),
    hashCacheKey(url),
  ])
  const safeAsset = assertSafeRelativePath(assetName, "cached asset").replace(/\//g, "_")
  const root = resolve(cacheDir, "decision-models", keyHash)
  const target = resolve(root, safeAsset)
  if (!target.startsWith(`${root}${sep}`)) {
    throw new Error(`Cached asset "${assetName}" escapes cache directory.`)
  }
  return target
}

async function readServerCache(
  targetPath: string,
  pin: string | undefined,
  label: string,
): Promise<Uint8Array | undefined> {
  try {
    const { readFile, unlink } = await import(/* @vite-ignore */ "node:fs/promises")
    const buf = await readFile(targetPath)
    const bytes = new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength)
    if (pin) {
      try {
        await verifySha256Integrity(bytes, pin, label)
      } catch {
        await unlink(targetPath).catch(() => {})
        return undefined
      }
    }
    return bytes
  } catch {
    return undefined
  }
}

async function writeServerCache(targetPath: string, bytes: Uint8Array): Promise<void> {
  const [{ dirname }, { mkdir, rename, writeFile }] = await Promise.all([
    import(/* @vite-ignore */ "node:path"),
    import(/* @vite-ignore */ "node:fs/promises"),
  ])
  await mkdir(dirname(targetPath), { recursive: true })
  const tmpPath = `${targetPath}.${process.pid}.${Date.now()}.tmp`
  await writeFile(tmpPath, bytes)
  await rename(tmpPath, targetPath)
}

async function readBrowserCache(
  url: string,
  pin: string | undefined,
  label: string,
): Promise<Uint8Array | undefined> {
  const cachesApi = (globalThis as { caches?: CacheStorage }).caches
  if (!cachesApi || typeof cachesApi.open !== "function") return undefined
  try {
    const cache = await cachesApi.open(BROWSER_CACHE_NAME)
    const hit = await cache.match(url)
    if (!hit) return undefined
    const bytes = new Uint8Array(await hit.arrayBuffer())
    if (pin) {
      try {
        await verifySha256Integrity(bytes, pin, label)
      } catch {
        await cache.delete(url).catch(() => {})
        return undefined
      }
    }
    return bytes
  } catch {
    return undefined
  }
}

async function writeBrowserCache(url: string, bytes: Uint8Array): Promise<void> {
  const cachesApi = (globalThis as { caches?: CacheStorage }).caches
  if (!cachesApi || typeof cachesApi.open !== "function") return
  try {
    const cache = await cachesApi.open(BROWSER_CACHE_NAME)
    await cache.put(url, new Response(new Uint8Array(bytes), { status: 200 }))
  } catch {
    // Cache Storage can reject in opaque origins or under storage quota pressure.
  }
}

export interface CachedRemoteAssetOptions {
  url: string
  assetName: string
  isPrimaryModel: boolean
  cache?: boolean
  cacheDir?: string
  integrity?: string | Record<string, string>
  fetchImpl?: typeof globalThis.fetch
  timeoutMs: number
  context: string
}

/**
 * Fetch a remote binary asset with optional disk / Cache Storage persistence
 * and SHA-256 integrity verification (verified before caching and on cache hits).
 */
export async function fetchCachedRemoteBytes(options: CachedRemoteAssetOptions): Promise<Uint8Array> {
  const pin = resolveIntegrityPin(options.integrity, options.assetName, options.isPrimaryModel)
  const useCache = Boolean(options.cache)
  const isServer = typeof window === "undefined"

  if (useCache) {
    if (isServer) {
      const cacheDir = options.cacheDir?.trim() || "./.ai-models"
      const diskPath = await resolveDiskCachePath(cacheDir, options.url, options.assetName)
      const cached = await readServerCache(diskPath, pin, options.url)
      if (cached) return cached

      const downloaded = await downloadAndVerify(options, pin)
      await writeServerCache(diskPath, downloaded)
      return downloaded
    }

    const cached = await readBrowserCache(options.url, pin, options.url)
    if (cached) return cached

    const downloaded = await downloadAndVerify(options, pin)
    await writeBrowserCache(options.url, downloaded)
    return downloaded
  }

  return downloadAndVerify(options, pin)
}

async function downloadAndVerify(
  options: CachedRemoteAssetOptions,
  pin: string | undefined,
): Promise<Uint8Array> {
  const response = await fetchRemoteAsset(options.fetchImpl, options.url, options.timeoutMs, options.context)
  if (!response.ok) {
    throw new Error(`${options.context}: could not fetch ${options.url} (HTTP ${response.status}).`)
  }
  const bytes = new Uint8Array(await response.arrayBuffer())
  if (pin) {
    await verifySha256Integrity(bytes, pin, options.url)
  }
  return bytes
}

export async function fetchCachedRemoteText(options: CachedRemoteAssetOptions): Promise<string> {
  const bytes = await fetchCachedRemoteBytes(options)
  return new TextDecoder().decode(bytes)
}
