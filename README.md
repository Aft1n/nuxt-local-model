# Nuxt Local Model

[![npm version][npm-version-src]][npm-version-href]
[![npm downloads][npm-downloads-src]][npm-downloads-href]
[![License][license-src]][license-href]

## Scalable local inference for Nuxt

<img src="https://raw.githubusercontent.com/Aft1n/nuxt-local-model/main/assets/module-banner.svg" alt="Nuxt Local Model banner" />

Note: This package is under active development. Please open issues if you run into anything unclear.

- [✨ &nbsp;Release Notes](/CHANGELOG.md)
- [📖 &nbsp;Documentation](https://github.com/Aft1n/nuxt-local-model)

A Nuxt module for local in-app AI inference in Nuxt 4 — supporting Hugging Face Transformers.js pipelines, typed ONNX Decision Models, and optional LiteRT (`.tflite`), GGUF (`node-llama-cpp` / `@wllama/wllama`), and Chrome Built-in AI (`browser-ai`) runtimes.

## Features

- Easily run local models in your Nuxt app across client and server
- Supports any Hugging Face Transformers.js task and model you want to configure
- Local typed **Decision Models** (`useDecisionModel()`, `getDecisionModel()`) with auto-narrowed TypeScript answers, disk/browser caching, and SHA-256 integrity pinning
- Reactive `useLocalModelStatus()` download progress with automatic WebGPU → WASM & quantized `dtype` negotiation
- Token streaming (`.stream()`) and zero-copy transferable worker buffers (`transfer: "typed-array"`)
- Production server governance via `serverLimits` (per-model concurrency semaphore, LRU `maxLoadedModels`, idle TTL eviction)
- Optional multi-runtime engines: **LiteRT** (`@litertjs/core`), **GGUF** (`node-llama-cpp` + `@wllama/wllama`), and **Chrome Built-in AI** (`browser-ai` with automatic local fallback) + automatic Nitro WASM asset mounting
- Modular subpath exports, `"sideEffects": false`, zero client bundle overhead for server-only apps, and hardened public runtime config redaction
- Auto-imported `useLocalModel()`, `prewarmLocalModel()`, `useLocalModelStatus()`, and `useDecisionModel()` composables
- Server-safe helpers `getLocalModel()` and `getDecisionModel()` for `server/api` and Nitro utilities
- Explicit `serverPrewarm` and `browserPrewarm` controls instead of implicit startup warmup
- Optional worker-backed execution on the server (`node:worker_threads`) or in the browser (Web Workers)
- Server runtime support for Node, Bun, and Deno across macOS, Linux, Windows, and Docker
- Persistent model cache directories so models are not re-downloaded on every deploy

## Quick Setup

Install the module into your Nuxt application with one command:

```bash
npx nuxi module add nuxt-local-model
```

## Manual Installation

If you prefer to install manually, run:

```bash
# Using npm
npm install nuxt-local-model

# Using yarn
yarn add nuxt-local-model

# Using pnpm
pnpm add nuxt-local-model

# Using bun
bun add nuxt-local-model
```

Then, add it to your Nuxt config:

```ts
export default defineNuxtConfig({
  modules: ["nuxt-local-model"],
})
```

## Usage

Once installed, you can use `useLocalModel()` in your Vue app code.

For server routes and utilities, use `getLocalModel()`.

If you want a browser model to start loading before a user interacts with the UI, use
`prewarmLocalModel()` or enable `browserPrewarm` in `nuxt.config.ts`.

If you want models to warm on the server during Nuxt startup, enable `serverPrewarm`
explicitly. Server routes using `getLocalModel()` do not automatically imply startup warmup.

### Basic Example

```vue
<script setup lang="ts">
const embedder = await useLocalModel("embedding")
const output = await embedder("Nuxt local model example")
</script>
```

### Server Example

```ts
// server/api/demo/search.get.ts
import { getLocalModel } from "nuxt-local-model/server"

export default defineEventHandler(async () => {
  const embedder = await getLocalModel("embedding")
  return await embedder("hello world")
})
```

### Defining Models in `nuxt.config.ts`

```ts
export default defineNuxtConfig({
  modules: ["nuxt-local-model"],
  localModel: {
    runtime: "auto", // auto-detect Node, Bun, or Deno on the server
    cacheDir: "./.ai-models", // one cache folder for downloads and reuse
    allowRemoteModels: true, // allow fetching missing models from Hugging Face
    allowLocalModels: true, // allow reusing cached / mounted model files
    defaultTask: "feature-extraction", // default pipeline type when a model entry does not override it
    serverPrewarm: false, // false disables startup warmup, true warms all aliases on server startup, or pass ["embedding"] for specific aliases
    serverWorker: false, // run inference in a server worker thread on Node, Bun, or Deno
    browserWorker: false, // run inference in a browser Web Worker; avoid this for very large models
    browserPrewarm: false, // false disables browser prewarm, true warms all aliases after app mount, or pass ["embedding"] to warm specific aliases
    models: {
      embedding: {
        task: "feature-extraction", // the pipeline type for this alias
        model: "Xenova/all-MiniLM-L6-v2", // the Hugging Face model id
        options: {
          dtype: "q8", // model loading option passed through to Transformers.js
        },
      },
    },
  },
})
```

Tip: a plain `localModel: { ... }` object is enough for Nuxt config IntelliSense, and configured
model aliases now flow into `useLocalModel("...")` / `getLocalModel("...")` suggestions automatically.
If you want to reuse the config as a separate constant elsewhere, `as const satisfies LocalModelRuntimeConfig`
is the most Nuxt-native way to preserve literal alias keys without a helper.
If you are writing server routes, import `getLocalModel()` from `nuxt-local-model/server`.
In Vue app code, `useLocalModel()` is auto-imported once the module is installed.

### Overriding Settings at the Call Site

You can still provide the options for the model call where it is used:

```vue
<script setup lang="ts">
const model = await useLocalModel("embedding", {
  pooling: "mean",
  normalize: true,
})
</script>
```

### Prewarming a Model in the Browser

```vue
<script setup lang="ts">
onMounted(() => {
  void prewarmLocalModel("embedding", {
    pooling: "mean",
    normalize: true,
  })
})
</script>
```

### Automatic Browser Prewarm

```ts
export default defineNuxtConfig({
  modules: ["nuxt-local-model"],
  localModel: {
    browserWorker: true,
    browserPrewarm: ["embedding"],
    models: {
      embedding: {
        task: "feature-extraction",
        model: "Xenova/all-MiniLM-L6-v2",
      },
    },
  },
})
```

Set `browserPrewarm: true` to warm every configured alias on app mount, or pass a string array to warm only selected aliases.

### Explicit Server Prewarm

```ts
export default defineNuxtConfig({
  modules: ["nuxt-local-model"],
  localModel: {
    serverPrewarm: ["embedding"],
    models: {
      embedding: {
        task: "feature-extraction",
        model: "Xenova/all-MiniLM-L6-v2",
      },
    },
  },
})
```

Set `serverPrewarm: true` to warm every configured alias during Nuxt startup, or pass a string array to warm only selected aliases.

This is separate from browser prewarm:

- `serverPrewarm` runs during Nuxt startup on the server
- `browserPrewarm` runs after `app:mounted` in the browser
- calling `getLocalModel()` inside a server route stays on-demand and does not automatically prewarm at startup

## Configuration Options

You can configure the module in your `nuxt.config.ts`:

```ts
export default defineNuxtConfig({
  modules: ["nuxt-local-model"],
  localModel: {
    runtime: "auto", // or "node", "bun", or "deno"
    cacheDir: "./.ai-models", // persistent cache folder for downloaded model assets
    allowRemoteModels: true, // download from Hugging Face if not yet cached
    allowLocalModels: true, // reuse local cache or mounted volume contents
    defaultTask: "feature-extraction", // default for aliases that do not override task
    serverPrewarm: false, // eager server-side prewarm: false, true, or a list of aliases
    serverWorker: true, // use a server worker thread so inference does not block the main server thread
    serverLimits: {
      maxLoadedModels: 2, // evict least-recently-used idle models from RAM
      idleTimeoutMs: 5 * 60_000, // unload idle models after 5 minutes
      maxConcurrency: 2, // cap concurrent inferences per model
      queueTimeoutMs: 15_000, // reject queued requests after 15s
    },
    browserWorker: false, // enable only if you intentionally want browser-side inference
    browserPrewarm: false, // eager browser-side prewarm: false, true, or a list of aliases
    debug: false, // enable verbose debug logging in server/browser workers
    features: {
      transformers: true, // disable if using only decisionModels
      decision: true, // disable if using only transformers/engines
    },
    models: {
      embedding: {
        task: "feature-extraction", // embeddings usually use feature-extraction
        model: "Xenova/all-MiniLM-L6-v2", // any Hugging Face model id you choose
        options: {
          dtype: "q8", // loading/config option forwarded to Transformers.js
        },
      },
    },
  },
})
```

If `onnxruntime-node` is not available in your server runtime, the module now falls back to the default Transformers.js backend instead of crashing during startup.

## Warmup Behavior

The module now separates on-demand model usage from startup warmup:

- `useLocalModel()` loads a model in browser code when you call it
- `getLocalModel()` loads a model on the server when you call it
- `serverPrewarm` is the only thing that triggers eager server startup warmup
- `browserPrewarm` is the only thing that triggers eager browser warmup

This makes static sites and mixed environments much easier to reason about. For example:

- a static docs site can use `browserPrewarm: ["embedding"]` without warming models during server startup
- an API service can use `serverPrewarm: true` if it wants lower-latency first requests

### Cache Directory

The cache directory controls where downloaded model files are stored and reused.

Recommended defaults:

- local development: `./.ai-models`
- Docker: mount a persistent volume to the same path

Important:

- the cache path in `nuxt.config.ts` must match the path inside the Docker container
- the folder name on your laptop does not have to match the Docker folder name
- what matters in production is the path the app reads inside the container

Example Docker runtime setup:

```bash
docker run \
  -e NUXT_LOCAL_MODEL_CACHE_DIR=/data/local-models \
  -v local-models:/data/local-models \
  your-image:latest
```

This ensures the model files stay available across redeploys and container restarts.

What this does:

- `NUXT_LOCAL_MODEL_CACHE_DIR=/data/local-models` tells the app which folder to use for model caching
- `-v local-models:/data/local-models` mounts a persistent Docker volume at that same folder
  - the first container start downloads missing models into the mounted cache folder
  - later starts reuse the models already stored there

You can rename the host-facing volume however you want. What matters is that the path inside
the container matches the cache path used by the module.

In Docker, the environment variable and volume path point the app to the mounted folder:

```dockerfile
ENV NUXT_LOCAL_MODEL_CACHE_DIR=/models-cache
VOLUME ["/models-cache"]
```

That means the Nuxt app will use `/models-cache` inside the container, and Docker will
attach a persistent volume there when you run the container with `-v`.

### Docker Volume Cache Example

If you want Docker to download model files on first launch and reuse them on later redeploys,
mount a persistent volume at the same cache path the app uses.

The build does not need to copy model files manually. The first container start writes them
into the mounted volume, and subsequent starts reuse whatever is already there.

```dockerfile
FROM node:22-alpine AS deps
WORKDIR /app

COPY package.json pnpm-lock.yaml ./
RUN corepack enable && pnpm install --frozen-lockfile

FROM deps AS build
WORKDIR /app

COPY . .

ENV NUXT_LOCAL_MODEL_CACHE_DIR=/models-cache
RUN pnpm run build

FROM node:22-alpine
WORKDIR /app

ENV NUXT_LOCAL_MODEL_CACHE_DIR=/models-cache
VOLUME ["/models-cache"]

COPY --from=build /app/.output ./.output
COPY --from=deps /app/node_modules ./node_modules

CMD ["node", ".output/server/index.mjs"]
```

Use this as a template in your Nuxt Docker build if you want a persistent cache path.
At runtime, the mounted volume should be attached to `/models-cache`, and the app will
download missing models into that volume the first time it runs.

In other words:

- your local dev cache can be `./.ai-models`
- your Docker cache can be `/models-cache`
- both are fine as long as the app config matches the environment it runs in

### Naming Rule

- `useLocalModel()` / `useDecisionModel()` are for frontend Vue components, pages, and composables
- `getLocalModel()` / `getDecisionModel()` are for `server/api` routes and Nitro utilities

Both use the same underlying model-loading logic, so the runtime behavior stays consistent.

### Decision Models

Decision models answer **bounded questions with probabilities** instead of
generating text. They use three primitives:

| Primitive | Question                              | Returns                                             |
| --------- | ------------------------------------- | --------------------------------------------------- |
| `noul`    | Is this true?                         | `noul` (0..1)                                       |
| `choice`  | Which of these options?               | `choice`, `probabilities`, `confidence`             |
| `score`   | Where does this sit on these levels?  | `score`, `probabilities`, `confidence`, `legend`    |

Register one in `nuxt.config.ts` under `decisionModels`. `source` accepts a
local directory (or `.onnx` file), a full `https://` URL, or a Hugging Face id:

```ts
export default defineNuxtConfig({
  modules: ["nuxt-local-model"],
  localModel: {
    decisionModels: {
      triage: {
        // Local directory holding your ONNX model files.
        source: "./models/triage",

        // Optional. Defaults to the bundled ONNX Runtime adapter.
        adapter: "~/decision-adapter",
      },
      sharedPrefix: {
        // Any of these works — no manual download needed:
        // source: "my-org/my-decision-model",
        // source: "my-org/my-decision-model@cf92c2f", // pinned revision
        // source: "https://huggingface.co/my-org/my-decision-model/resolve/main/onnx/",
        source: "my-org/my-decision-model",
        adapter: "shared-prefix",
        // revision: "cf92c2f", // alternative to the @revision suffix
      },
    },
  },
})
```

Remote `source` values resolve on first use and are loaded into memory per
process by default (`.onnx` URLs download the weights; Hugging Face ids resolve
to `…/resolve/<revision>/` and fetch from there). Set `cache: true` to persist
downloaded files into `cacheDir` on the server or browser Cache Storage, and
optionally pass `integrity` (`"sha256-..."` or a per-file map) to verify weights
before caching or loading. Pass `fetch` in the definition to proxy or
authenticate downloads. `revision` defaults to `main` — pin a commit for
reproducible deploys.

Configured `decisionModels` aliases are also generated into
`NuxtDecisionModelRegistry` for autocomplete in `useDecisionModel("...")` and
`getDecisionModel("...")`, and `decide()` narrows `choice` answers directly to
the literal keys of each question's `criteria` without manual type assertions.

Then evaluate it:

```vue
<script setup lang="ts">
const triage = await useDecisionModel("triage")

const { answers } = await triage.decide({
  state: "We were billed twice. Please refund the duplicate.",
  questions: {
    department: {
      type: "choice",
      instructions: "Which team should handle this?",
      criteria: {
        billing: "invoices, payments and refunds",
        technical: "bugs and integration problems",
        other: "everything else",
      },
    },
    urgency: {
      type: "score",
      instructions: "How urgent does this look?",
      criteria: ["not urgent", "soon", "blocking"],
    },
    wants_refund: {
      type: "noul",
      instructions: "Does the user explicitly ask for a refund?",
    },
  },
})

answers.department.choice // "billing"
answers.department.confidence // 0.78
answers.wants_refund.noul // 0.96
</script>
```

Questions are validated before inference: `choice` needs 2–255 options,
`score` needs 2–10 levels, and every question needs `instructions`. This is
what bounds the answer space, so a `choice` can only ever return one of the
options you supplied.

#### Runtimes

Pick by graph layout:

| Your model looks like… | `adapter:` | What runs |
|---|---|---|
| Single-graph encoder + head — `input_ids` in, per-question logit tensors out | *omit* (default) | One forward pass; outputs matched by id → `outputMap` → single-pair fallback |
| Manifest directory — `manifest.json` + tokenizer + `model.onnx`, prefix/candidate feeds | `"shared-prefix"` | One prefix run per question, candidates batched |
| Anything else — reranker API, remote gateway, custom graph | `"~/my-adapter"` | Your `DecisionModelAdapter` factory; cache, dispose and validation reused |

The default runtime is **ONNX**, executed in-process by ONNX Runtime — no
external service, no Python export step. `onnxruntime-node` is a dependency of
this module, so the server needs no extra install; add `onnxruntime-web` for
the browser:

```bash
pnpm add onnxruntime-web
```

This adapter runs on **CPU by default** — the safe choice for CPU-only hosts.
Set `sessionOptions.executionProviders` (e.g. `["webgpu"]`) to override it.
It is deliberately tolerant about graph conventions:

- **Output names.** An output is matched to a question by its exact question
  id, then by `outputMap`, and finally by the single-output/single-question
  fallback. A graph naming its output `logits` therefore works via
  `outputMap: { logits: "department" }`. If no output matches any requested
  question, the call throws naming both sides rather than answering nothing.
- **Shapes.** `[batch, classes]` and `[1, classes]` tensors are read from their
  last axis, so a batched head needs no reshaping.
- **Fixed-width heads.** A 5-logit head answering a 3-option question is sliced
  to 3; a 2-logit head is padded with a neutral zero logit so every declared
  option still gets a probability and they still sum to 1.

Add `tokenizer: "<hf-id>"` when your checkpoint ships its own vocabulary —
the bundled tokenizer defaults to `Xenova/all-MiniLM-L6-v2` otherwise. Without
`maxTokens` the tokenizer's own context length applies and nothing is
truncated; set `maxTokens` to bound encoding, and the result then reports
`usage: { stateTokens, truncated }`.

> **Verification status.** The adapter's request validation, output mapping,
> shape handling and logit projection are covered by tests, and CPU
> execution through `onnxruntime-node` is confirmed. It has **not** been run
> end-to-end against a published decision checkpoint, so no specific model is
> claimed to work unmodified. A graph convention beyond the above needs a
> custom adapter.

#### Shared-prefix models

`adapter: "shared-prefix"` runs a manifest-directory export — `manifest.json` +
tokenizer + `model.onnx` — with the batching this layout uses: one prompt prefix
per question, all candidates scored in one batched forward pass. The same three
`source` forms work (local dir, URL, Hugging Face id):

```ts
decisionModels: {
  sharedPrefix: {
    source: "my-org/my-decision-model",
    adapter: "shared-prefix",
    // subdir: "onnx_browser", // export dir for bare HF ids; defaults to "onnx/"
  },
}
```

Needs the optional peer `@huggingface/tokenizers` (the export's own
`tokenizer.json` is used, not MiniLM). `score` levels must be distinct finite
numbers — the score is the probability-weighted expectation over them. `noul`
accepts optional `criteria: { true/false }` (or `{ yes/no }`) meanings, scored
as the two candidates and embedded in the state as the reference renderer does;
without them generic Yes/No phrasing is scored.

Verified end-to-end against
[`hotchpotch/bekko-system-one-v0-17m`](https://huggingface.co/hotchpotch/bekko-system-one-v0-17m)
(`subdir: "onnx_browser"`): `choice` and `noul` probabilities match the
model's reference runtime bit-for-bit on the exercised inputs.

#### Custom Runtimes

For any other engine — a custom graph layout, a remote gateway, or a different
library — implement `DecisionModelAdapter` and point `adapter` at it. The
factory receives the resolved definition and returns a judge:

```ts
// decision-adapter.ts
import type { DecisionModelAdapter } from "nuxt-local-model"

export default function createAdapter(): DecisionModelAdapter {
  return {
    async decide(request) {
      return { answers: { /* your typed answers */ } }
    },
  }
}
```

#### Confidence

`confidence` is a distribution-concentration score, `1 - H(p) / ln(N)`: `0`
when probabilities are uniform, approaching `1` when one candidate dominates.
It is **not** a calibrated correctness estimate. Use `choice` or the winning
probability when you need a meaningful threshold, and treat low confidence as a
signal to abstain or escalate.

#### Server Routes

Nitro routes do not receive Nuxt's app auto-imports, so use `getDecisionModel()`
there. The module installs a Nitro plugin that publishes the server-side
config, so no extra setup is needed:

```ts
// server/api/triage.post.ts
import { getDecisionModel } from "nuxt-local-model/server"

export default defineEventHandler(async (event) => {
  const { state } = await readBody(event)
  const triage = await getDecisionModel("triage")
  return triage.decide({ state, questions: { /* ... */ } })
})
```

### Modular Subpath Imports & Feature Toggles

Every subsystem can be imported directly without pulling unrelated runtimes, and the package declares `"sideEffects": false` for aggressive tree-shaking:

- `nuxt-local-model/client` — `useLocalModel`, `prewarmLocalModel`, `useLocalModelStatus`
- `nuxt-local-model/status` — `useLocalModelStatus` (reactive browser download progress & negotiated device)
- `nuxt-local-model/server` — `getLocalModel`, `resetLocalModelCache`, `getDecisionModel`, `resetDecisionModelCache`
- `nuxt-local-model/server/transformers` — server-only `getLocalModel` / `resetLocalModelCache` without decision model code
- `nuxt-local-model/decision` — `useDecisionModel` without Transformers.js pipeline code
- `nuxt-local-model/decision/server` — server-only `getDecisionModel`
- `nuxt-local-model/decision/onnx` — standalone default ONNX decision adapter
- `nuxt-local-model/decision/shared-prefix` — standalone shared-prefix decision adapter
- `nuxt-local-model/decision/validate` — zero-dependency request/question validator
- `nuxt-local-model/engines/litert` — standalone `@litertjs/core` `.tflite` browser adapter
- `nuxt-local-model/engines/gguf` — standalone universal GGUF adapter (`node-llama-cpp` + `@wllama/wllama`)
- `nuxt-local-model/engines/browser-ai` — standalone Chrome Built-in AI adapter with fallback
- `nuxt-local-model/config` — zero-dependency `defineLocalModelConfig` and TypeScript types

You can also disable unused subsystems in `nuxt.config.ts`:

```ts
export default defineNuxtConfig({
  modules: ["nuxt-local-model"],
  localModel: {
    features: {
      transformers: true,
      decision: false,
    },
  },
})
```

### Browser Download Progress, WebGPU Negotiation & Streaming

`useLocalModelStatus(alias)` tracks reactive download progress, negotiated hardware (`webgpu` → `wasm`), and quantized `dtype` (`fp16`/`q4`/`q8` based on `navigator.deviceMemory`). Pipelines also expose `.stream(input, options)` and zero-copy worker buffers (`transfer: "typed-array"`):

```vue
<script setup lang="ts">
const { status, progress, device } = useLocalModelStatus("chat")
const chat = await useLocalModel("chat")

const reply = ref("")
for await (const chunk of chat.stream?.("Summarize Nuxt Nitro.") ?? []) {
  reply.value += chunk.token
}

// Zero-copy TypedArray transfer across Web Workers / Node worker threads:
const embedder = await useLocalModel("embedding")
const vector = await embedder("hello", { transfer: "typed-array" })
</script>
```

### Server Concurrency Limits & Idle Eviction

Prevent OOM restarts and CPU thrashing in production with `serverLimits`:

```ts
export default defineNuxtConfig({
  localModel: {
    serverLimits: {
      maxLoadedModels: 2,
      idleTimeoutMs: 5 * 60_000,
      maxConcurrency: 2,
      queueTimeoutMs: 15_000,
    },
  },
})
```

### Decision Model Caching & SHA-256 Integrity

Enable persistent caching (`cacheDir` on server, Cache Storage in browser) and supply-chain verification on `decisionModels`:

```ts
export default defineNuxtConfig({
  localModel: {
    decisionModels: {
      bekko: {
        source: "hotchpotch/bekko-system-one-v0-17m",
        subdir: "onnx_browser",
        adapter: "shared-prefix",
        revision: "b886a1f9b91f4e8368d7830080d52d955e2c8dfa",
        cache: true,
        integrity: {
          "model.onnx": "sha256-...",
        },
      },
    },
  },
})
```

### Multi-Runtime Engines (`litert`, `gguf`, `browser-ai`)

Alongside the default `"transformers"` engine, aliases in `localModel.models` can opt into optional peer engines. WASM assets for `@litertjs/core` and `@wllama/wllama` are mounted automatically via Nitro `publicAssets` when configured:

```ts
export default defineNuxtConfig({
  localModel: {
    models: {
      vision: {
        engine: "litert", // optional peer: @litertjs/core (.tflite in browser)
        source: "/models/mobilenet_v3.tflite",
        accelerator: "auto", // probes WebGPU -> WebNN -> WASM
      },
      localLlm: {
        engine: "gguf", // optional peers: node-llama-cpp (server) & @wllama/wllama (browser)
        source: "Qwen/Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-q4_k_m.gguf",
      },
      instantSummary: {
        engine: "browser-ai", // Chrome Built-in LanguageModel API (0-byte download)
        fallback: "localLlm", // automatic fallback when unsupported or on server
      },
    },
  },
})
```

### Config Visibility

`runtimeConfig.public` is serialized to every client, so the module redacts
server-only and sensitive fields from it:

- `cacheDir`, `runtime`, `allowLocalModels`, `serverPrewarm`, `serverWorker`, `serverWorkerEntry`, `serverLimits` — server-only topology, limits, and filesystem paths
- `models.*.options` and `models.*.engineOptions` secrets — `token`, `headers`, `cache_dir`, `local_files_only`, `session_options`
- `decisionModels.*.adapter` — resolved to an absolute build-machine path (only bundled presets like `"shared-prefix"` are published)
- `decisionModels.*.cacheDir`, `decisionModels.*.sessionOptions`, and `fetch` — server filesystem paths, private-host credentials, or non-serializable functions

The full definitions live on the private `runtimeConfig.localModel`, which only
the server bundle receives. Adapter specifiers are resolved to absolute paths
at build time, so you can keep writing `~/my-adapter` in `nuxt.config.ts`.

Because `adapter` is redacted, a browser `useDecisionModel()` reading public
config sees no specifier and silently falls back to the bundled ONNX adapter —
pass a custom adapter through the `adapter` **option** of `useDecisionModel()`
to use your own in the browser.

### Worker Mode

You can choose where the model runs:

- `serverWorker: true` runs model inference in a Node worker thread on your Nuxt server
- `browserWorker: true` runs model inference in a browser Web Worker

This is useful if you want to keep heavy inference off the main request or UI thread.

Be careful with `browserWorker` and large models:

- the model must be downloaded into the user’s browser
- 100s of MB models can be slow or impractical for client delivery
- server worker mode is usually the better default for large models

### Server Worker vs Browser Worker

| Mode            | Where it runs                    | Best for                                                    | Tradeoff                                  |
| --------------- | -------------------------------- | ----------------------------------------------------------- | ----------------------------------------- |
| `serverWorker`  | Nuxt server / Node worker thread | Large models, shared cache, server-rendered apps            | Uses server CPU and memory                |
| `browserWorker` | User’s browser Web Worker        | Small client-side models, privacy-sensitive local inference | Model must be downloaded into the browser |

## Transformers.js Docs

For model/task behavior and runtime options, see the official Transformers.js docs:

- [Transformers.js docs](https://huggingface.co/docs/transformers.js/main)
- [Environment settings](https://huggingface.co/docs/transformers.js/main/api/env)
- [Pipeline behavior](https://huggingface.co/docs/transformers/en/main_classes/pipelines)

## Playground

This package includes a playground app inside `playground/` demonstrating both:

- Server-backed embeddings & in-memory semantic search (`/api/demo/notes`, `/api/demo/search`)
- Message classification using the `hotchpotch/bekko-system-one-v0-17m` shared-prefix decision model (`/api/bekko`, `/api/triage`)

Run it with:

```bash
npm run dev
```

## Notes

- This module is intentionally generic and does not ship opinionated preset models.
- You can register any task/model combination supported by `@huggingface/transformers`, local ONNX decision checkpoints, or opt into optional peer engines (`litert`, `gguf`, `browser-ai`).

[npm-version-src]: https://img.shields.io/npm/v/nuxt-local-model?style=flat-square
[npm-version-href]: https://www.npmjs.com/package/nuxt-local-model
[npm-downloads-src]: https://img.shields.io/npm/dm/nuxt-local-model?style=flat-square
[npm-downloads-href]: https://www.npmjs.com/package/nuxt-local-model
[license-src]: https://img.shields.io/npm/l/nuxt-local-model?style=flat-square
[license-href]: https://opensource.org/licenses/MIT
