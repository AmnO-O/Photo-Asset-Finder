# API contract

This repository has two HTTP interfaces:

1. **Web app API** - Express server in `server.ts`, used by the React UI.
2. **Space API** - one Gradio function in `hf-space/app.py`, used by the Hugging Face Space demo.

Both use JSON, except the Space HTML result.

---

## 1. Web app API

Base URL: `http://localhost:3000` in local dev (`PORT` and `HOST` come from the environment).
All request and response bodies are JSON (`Content-Type: application/json`).

Errors use this shape:

```json
{ "error": "human readable message" }
```

Status codes: `400` bad request body or invalid URL, `500` PinPoint dataset error,
`502` external backend error.

### Data types

`GalleryAsset`

| Field | Type | Notes |
|---|---|---|
| `id` | string | Unique asset id, e.g. `plate-01` or a PinPoint signature |
| `title`, `collection`, `year`, `medium`, `dimensions`, `lighting`, `palette` | string | Display metadata |
| `tags` | string[] | Lower-case keywords |
| `kind` | `"photo"` \| `"plate"` | |
| `imageUrl` | string? | Relative path or remote URL |
| `poolerOutput` | number[64] | Pre-projection vector; the engine projects it to 32-d |
| `embedding` | number[]? | Optional explicit embedding override |
| `isCustom` | boolean? | True for images uploaded in the browser |

`RetrievalRequest`

| Field | Type | Notes |
|---|---|---|
| `referenceIds` | string[] | 0-2 gallery asset ids. Required for `composed`, `image` and `sketch` |
| `instruction` | string | Text instruction. Required for `text`, optional for `image` |
| `mode` | `"composed"` \| `"image"` \| `"text"` \| `"sketch"` | `sketch` uses the composed path; the drawing is sent as a reference asset |
| `fusion` | `"mean"` \| `"attention"` | Multi-image fusion when two references are given |
| `topK` | number | Maximum number of matches returned (>= 1) |
| `excludeReferences` | boolean | Drop the reference assets from the result list |
| `subsetIds` | string[]? | If given, search only inside this subset |
| `enableRerank` | boolean | Adds the Stage 2 score with weight `fusionAlpha` |
| `fusionAlpha` | number | 0..1. `0` means Stage 1 only, default `0.35` |

`RankedMatch`: `asset` (GalleryAsset), `rank` (1-based), `stage1Score`, `stage2Score`,
`fusedScore`, `visualAffinity`, `textAlignment`, `matchedTerms` (string[]).

`RetrievalResponse`: `matches` (RankedMatch[]), `latencyMs`, `fusionWeights` (number[]),
`galleryCount`, `mode`, `fusion`.

### GET /api/health

Reports the engine state. The UI uses `pinpointData` to show or hide the Dataset page.

```json
{
  "ok": true,
  "engine": "typescript-cir-v1",
  "galleryCount": 18,
  "pinpointData": false,
  "externalBridgeConfigured": false,
  "llmConfigured": false
}
```

- `galleryCount` is the size of `CURATED_GALLERY` (10 curated images + 8 PinPoint samples).
- `pinpointData` is true only when a licensed file exists in `data/pinpoint-dataset/`.
- `llmConfigured` is true when `LLM_API_KEY` is set for the optional `Improve text` helper.

### GET /api/assets

```json
{ "assets": [ { "id": "plate-01", "...": "GalleryAsset fields" } ] }
```

Returns the 18 built-in curated assets.

### GET /api/hf-gallery

Returns the list of the 2,037 images in the BGE-VL Space gallery: ids (PinPoint image
signatures) and public Pinterest image URLs. Read from
`hf-space/gallery/gallery.json`, cached in memory. No image files are served
from the repo. The UI calls this only when it needs the list: in Browse, in the
photo picker, and to score a benchmark query.

```json
{ "source": "huggingface-space", "count": 2037, "images": [{ "id": "<signature>", "url": "https://i.pinimg.com/736x/aa/bb/cc/<signature>.jpg" }] }
```

Errors: `404` when `gallery.json` is missing on the server.

### GET /api/photos/:id

Downloads one gallery photo as an attachment. `:id` is a PinPoint signature. The
image host sends no CORS headers, so the browser cannot save the file directly.
Only photos listed in `gallery.json` are served.

Errors: `404` for an id outside the gallery; `502` when the image host fails.

### GET /api/pinpoint-assets

Query parameters: `offset` (default 0), `limit` (1-500, default 24), `all=true|1` (ignore `limit`).
Reads `data/pinpoint-dataset/image_attribution.json`; returns an empty list when the file is missing.

```json
{ "assets": ["GalleryAsset"], "offset": 0, "limit": 24, "total": 0, "hasMore": false }
```

### GET /api/pinpoint-eda

Query parameters: `limit` (1-24, default 9), `offset` (default 0), `q` (text search),
`group` (default `All`), `length` (`short` \| `medium` \| `long` \| `all`), `refs` (`1` \| `2` \| `all`).

```json
{
  "source": "local-disk",
  "diskFile": "pinpoint_licensed.parquet",
  "attributionCount": 0,
  "queries": ["BenchmarkQuery"],
  "assets": ["GalleryAsset"],
  "offset": 0,
  "limit": 9,
  "pageIndex": 0,
  "pageCount": 1,
  "total": 5,
  "datasetTotal": 5,
  "summary": {
    "totalQueries": 5,
    "singleRefCount": 4,
    "multiRefCount": 1,
    "avgInstructionWords": 7.4,
    "groups": [{ "key": "Context Fit", "label": "Context Fit", "count": 2 }],
    "categories": [{ "key": "Context Fit", "label": "Context Fit", "count": 2 }],
    "wordBuckets": [{ "key": "short", "label": "1-4 words", "count": 0 }]
  }
}
```

When no licensed file exists, the endpoint falls back to the 5 bundled
`EDA_BENCHMARK_QUERIES` and returns `"source": "bundled-sample"`. The UI hides the EDA tab
in that case.

### POST /api/retrieve

Request body:

```json
{
  "request": {
    "referenceIds": ["plate-01"],
    "instruction": "cool overcast coastal mist and volcanic sea stack in water",
    "mode": "composed",
    "fusion": "attention",
    "topK": 10,
    "excludeReferences": true,
    "enableRerank": true,
    "fusionAlpha": 0.35
  },
  "customAssets": [],
  "externalBackendUrl": "optional http(s) URL of a Python backend"
}
```

- `customAssets` is optional. These are images uploaded in the browser and are added to the
  built-in gallery for this request.
- If `externalBackendUrl` is set, or `EXTERNAL_RETRIEVAL_API_URL` is set on the server,
  the server forwards `request` (nothing else) as JSON to `<url>/retrieve` with an 8 s timeout.
  A non-2xx upstream answer returns `502`. The response then has `"source": "external-python"`.
- Otherwise the built-in TypeScript engine runs and the response has `"source": "built-in"`.

Response (`200`):

```json
{
  "source": "built-in",
  "matches": [
    {
      "asset": { "id": "plate-02", "...": "GalleryAsset fields" },
      "rank": 1,
      "stage1Score": 0.71,
      "stage2Score": 0.64,
      "fusedScore": 0.69,
      "visualAffinity": 0.70,
      "textAlignment": 0.72,
      "matchedTerms": ["coastal", "mist"]
    }
  ],
  "latencyMs": 0.6,
  "fusionWeights": [],
  "galleryCount": 18,
  "mode": "composed",
  "fusion": "attention"
}
```

Errors: `400` for an invalid request or a non-http(s) backend URL.

### POST /api/hf-retrieve

Runs one query on the fine-tuned BGE-VL model through the Hugging Face Space
(CPU by default; set `USE_ZEROGPU=1` on the Space to use the GPU). The server
converts the reference photos to base64 data URLs, sends
one JSON request to the Space's `retrieve_api`, and maps the returned cards into
`RankedMatch` objects. Space URL: `HF_SPACE_URL` environment variable, default
`https://amno-o-photo-asset-finder.hf.space`. Timeout: `HF_TIMEOUT_MS`, default
180000 ms.

Request body:

```json
{
  "referenceIds": ["plate-01"],
  "instruction": "cool overcast coastal mist and volcanic sea stack in water",
  "mode": "composed",
  "topK": 8,
  "customAssets": []
}
```

- `mode`: `composed`, `image`, `text` or `sketch`. `sketch` with an instruction
  becomes `composed`, and `sketch` without one becomes `image`.
- An asset in `customAssets` with `"collection": "Sketch"` is a drawing, also next to a photo
  in `composed` mode. In `sketch` mode every reference is one. The Space then uses its sketch search.
- `referenceIds` may name built-in assets, `customAssets`, or browser-uploaded
  `data:` assets. Assets without a photo (the generated plates) return `400`.
- `topK` is clamped to 1-50.
- `customAssets` only needs the assets named in `referenceIds`. The body limit is 12 MB.

Response (`200`): a `RetrievalResponse` with `"source": "huggingface-space"`,
`galleryCount` (read from the Space summary: 2,037 for the current built gallery),
`latencyMs` (includes network and Space wake-up),
and one match per returned card. Each synthetic asset uses the PinPoint signature as
its id, so it matches benchmark ground truth ids, and has the remote image URL. Scores are the model's cosine similarity
(for a search with a drawing: the cosine similarity after the averages are subtracted, which can be below zero).
For a drawing, `guesses` lists up to five words for what it may show, best first. Otherwise it is empty.

Errors: `400` for a missing instruction, missing reference or asset without a
photo; `502` when the Space fails or times out (for example a Space that did
not wake in time, or `ZeroGPU quota exceeded` when the Space runs with
`USE_ZEROGPU=1`). The UI never falls back to the built-in engine when this
endpoint fails.

### POST /api/improve-query

Optional helper for the **Improve text** button on the Search page. It asks an LLM to
rewrite a short instruction into one clearer sentence. It never changes the
ranking: the search still runs on BGE-VL (HF Space) or the built-in engine.

Request:

```json
{ "instruction": "foggy morning", "mode": "text" }
```

- `instruction`: 1-600 characters.
- `mode`: `composed`, `image`, `sketch` or `text` (optional, default `text`).

Response:

```json
{ "instruction": "A quiet street in thick morning fog, soft grey light and low contrast.", "model": "openai/gpt-oss-120b" }
```

Environment:

| Variable | Default | Notes |
|---|---|---|
| `LLM_API_KEY` | (none) | Required. Free key from Groq (`https://console.groq.com/keys`) or OpenRouter |
| `LLM_MODEL` | `openai/gpt-oss-120b` | Any chat model on the endpoint |
| `LLM_API_URL` | `https://api.groq.com/openai/v1/chat/completions` | Any OpenAI-compatible chat completions URL |

Errors: `400` for empty or too long text; `429` when the LLM free limit is
reached or one IP sends more than 10 requests a minute; `502` when the LLM fails,
returns an empty answer, or takes longer than 25 s; `503` when `LLM_API_KEY` is
not set.

### POST /api/evaluate

Runs the five-query benchmark (`BENCHMARK_QUERIES`) on `CURATED_GALLERY`.

Request body (all fields optional):

```json
{ "enableRerank": true, "fusionAlpha": 0.35, "fusion": "attention" }
```

Response (`200`) is an `EvaluationSummary`:

```json
{
  "metrics": {
    "Recall@1": 0.8, "Precision@1": 0.8, "mAP@1": 0.8, "Hit@1": 0.8,
    "Recall@5": 0.8, "Hit@5": 0.8, "Recall@10": 0.8, "Hit@10": 0.8, "mAP@10": 0.8,
    "SubsetRecall@1": 0.8, "SubsetRecall@5": 0.8, "subset_queries": 5, "queries": 5
  },
  "perQuery": [
    {
      "queryId": "cirr-001",
      "protocol": "cirr",
      "group": "environment-shift",
      "instruction": "cool overcast coastal mist and volcanic sea stack in water",
      "referenceIds": ["plate-01"],
      "positiveIds": ["plate-02"],
      "negativeIds": ["plate-03", "plate-06"],
      "topPredictions": ["plate-02", "...", "..."],
      "rankedIds": ["..."],
      "positiveRanks": [{ "id": "plate-02", "rank": 1 }],
      "negativeRanks": [{ "id": "plate-03", "rank": 5 }],
      "hitAt1": true, "hitAt3": true, "hitAt5": true, "hitAt10": true,
      "reciprocalRank": 1
    }
  ]
}
```

`perQuery` has one entry per benchmark query. Metrics are averaged over all queries
(`mAP@K` and `Hit@K` for K = 1, 3, 5, 10). The Benchmarks page calls the same
code directly in the browser, so it gives the same numbers.

---

## 2. Space API (`hf-space/app.py`)

The Hugging Face Space runs the fine-tuned `BAAI/BGE-VL-large` checkpoint and
searches `gallery/index.faiss` with FAISS `IndexFlatIP` (2,000 images, 768-d).

- `retrieve` (`api_name="retrieve"`): the Gradio UI entry point (example query
  or files picked in the browser).
- `retrieve_api` (`api_name="retrieve_api"`): a JSON-string entry point for the
  web app adapter. One input, a JSON string:
  `{"refs": ["data:image/jpeg;base64,..."], "instruction": "...", "mode": "composed", "top_k": 8}`.
  `refs` holds 0-2 data URLs. Output is the same HTML as `retrieve`.

Each result card carries `data-id`, `data-score` and `data-url` attributes, which
the web app adapter parses.

### Inputs (in order)

| Position | Field | Type | Notes |
|---|---|---|---|
| 0 | `example_label` | string | A label from `gallery.json` `examples[].label`, or the exact string `"Custom upload (use the file picker below)"` |
| 1 | `ref_files` | filepath[] \| null | 1-2 reference images. Ignored when an example is chosen |
| 2 | `instruction` | string | Text instruction. Empty uses the example's instruction |
| 3 | `mode` | `"composed"` \| `"image"` \| `"text"` | |
| 4 | `top_k` | number | 1-12 |

Output: one HTML string. On error it contains `<p class="paf-error">...</p>`;
on success it lists `<b>#rank</b>`, the score, the image URL and the image id.

Rules: `text` needs an instruction; `composed` and `image` need 1-2 reference images;
`composed` also needs an instruction. Reference images of the chosen example are
removed from its own results.

### Calling `retrieve_api` over HTTP (what the web app does)

```bash
# 1. Start the call; the answer contains an event_id
curl -s -X POST https://<space-host>/gradio_api/call/retrieve_api \
  -H "Content-Type: application/json" \
  -d '{"data": ["{\"refs\": [], \"instruction\": \"deep navy dress\", \"mode\": \"text\", \"top_k\": 3}"]}'

# 2. Read the result (server-sent events; the `data:` line after `event: complete` holds the HTML)
curl -s https://<space-host>/gradio_api/call/retrieve_api/<event_id>
```

### Calling the UI function over HTTP (Gradio REST)

Endpoint: `POST https://<space-host>/gradio_api/call/retrieve`

```bash
# 1. Start the call; the answer contains an event_id
curl -s -X POST https://<space-host>/gradio_api/call/retrieve \
  -H "Content-Type: application/json" \
  -d '{"data": ["query_00043 - Change this to deep navy", null, "", "composed", 8]}'

# 2. Read the result (server-sent events; the last "data:" line holds the HTML)
curl -s https://<space-host>/gradio_api/call/retrieve/<event_id>
```

File uploads in the REST API need the Gradio upload endpoint first
(`POST /gradio_api/upload`), then pass the returned path in `ref_files`. From the Gradio
web page the file picker handles this for you.

### Example labels

Each label comes from `hf-space/gallery/gallery.json`:

```
query_00001 - Show a dress appropriate for this place
query_00043 - Change this to deep navy
query_00729 - bedroom, same aesthetic
query_00424 - Use traditional pots
```

### Error responses from the Space HTTP layer

The Gradio layer itself returns `422` for a missing or badly typed input. The
checkpoint is downloaded from the model repo named by the `MODEL_REPO` variable
(`retriever.pt`) on the first request, because a free Space repo is limited to 1 GB.
If the checkpoint or `gallery/index.faiss` is missing, the call completes with a
Gradio error event instead of HTML.
