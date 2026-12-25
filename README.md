# Photo-Asset-Finder

Composed Image Retrieval (CIR) system built around a modular **Retrieve → Rerank → Score Fusion** pipeline.

Live demo: https://photo-asset-finder.onrender.com/

[![Demo: a drawing of a cat finds cats, and one click corrects a drawing of a shoe](docs/demo/demo.gif)](docs/demo/demo.mp4)

[Watch the full demo](docs/demo/demo.mp4) (1 min 41 s, with sound).

- **Draw it:** the photos change after every stroke. If the app misreads the drawing, one click on the right word corrects it.
- **Describe it:** search with a few words.
- **Change it:** pick a photo and say what should be different, for example "change this to deep navy" or "shoes that go with this".

The full write-up is in [`report/main.tex`](report/main.tex).

## Project Structure

```text
Photo-Asset-Finder/
├── server.ts                  # Express BFF + Vite dev/static server
├── src/                       # React 19 + Tailwind v4 web UI & TS fallback engine
│   ├── components/            # SearchView, SketchPanel, BrowseView, EdaView, BenchmarksView, PipelineView, dialogs
│   ├── core/                  # retrieval.ts, evaluate.ts, eda.ts, references.ts, searchUrl.ts, sketch.ts, types.ts
│   └── data/                  # Curated sample gallery & benchmark queries
├── hf-space/                  # Hugging Face Space inference service (Gradio + FAISS)
│   ├── app.py                 # BGE-VL-large + FAISS IndexFlatIP server
│   ├── src/sketch.py          # Ranking for queries with a drawing
│   ├── build_index.py         # Build gallery/index.faiss & gallery/gallery.json
│   ├── build_sketch.py        # Build gallery/sketch.npz
│   ├── eval_sketch.py         # Measure the sketch search
│   └── gallery/               # Indexed gallery metadata & FAISS vectors
├── ml/                        # Shared PyTorch core for training & inference
│   ├── config.py              # ModelConfig, IndexerConfig, TrainStage1Config, PipelineConfig
│   ├── indexer.py             # Stage 0: PoolerCache [N, 1024] & on-the-fly visual_projection
│   ├── retriever.py           # Stage 1: BGERetriever, MultiImageFusion, VectorSearch
│   └── pipeline.py            # End-to-end Stage 0 + Stage 1 retrieval orchestration
├── training/                  # Training & evaluation scripts
│   ├── datasets/              # CIRR & PinPoint dataloaders
│   ├── train_stage1.py        # Stage 1 trainer (InfoNCE + Hard Negatives, Warmup+Cosine, AMP)
│   ├── train_stage2.py        # Stage 2 trainer
│   ├── evaluate.py            # Recall@K, mAP@K, Hit@K, SubsetRecall@K
│   └── requirements-train.txt
├── notebooks/                 # Kaggle training notebooks
│   └── kaggle_stage0_stage1.ipynb
├── pinpoint-data/             # PinPoint sample dataset & gallery signatures
└── tests/                     # Unit tests
    ├── test_sketch.py
    └── test_stage0_stage1.py
```

## Pipeline Architecture (Stage 0 & Stage 1)

```mermaid
flowchart LR
    subgraph Stage0["Stage 0 (Offline, 1 lần)"]
        G["Gallery N ảnh"] --> ViT["BGE-VL ViT-L/14 (frozen)"]
        ViT --> Cache["PoolerCache [N, 1024] fp16"]
    end

    subgraph Stage1["Stage 1 (Online + Fine-tune projection)"]
        Q["1-2 Ref Images + Instruction"] --> Ret["BGERetriever + MultiImageFusion"]
        Ret --> QE["Query Embedding [B, 768]"]
        Cache --> Proj["visual_projection + L2 Norm: G [N, 768]"]
        QE --> Search["VectorSearch (GPU top-C)"]
        Proj --> Search
        Search --> TopC["Top-C Candidates"]
    end
```

### Stage 0: Offline Pooler Cache (`ml/indexer.py`)
- Encodes gallery images once with `BAAI/BGE-VL-large` (`ViT-L/14`) into pre-projection `pooler_output [N, 1024]` (`float16`).
- Because Stage 1 (`policy="projection"`) only updates `visual_projection` (`1024 -> 768`) and `text_projection`, re-indexing after fine-tuning only projects cached `[N, 1024]` vectors on-the-fly instead of re-running ViT-L/14 over 100k+ images.

### Stage 1: BGE-VL Retriever & Vectorized Search (`ml/retriever.py`, `training/train_stage1.py`)
- **Query Encoding**: Supports 1–2 reference images via `MultiImageFusion` (`mean` or `attention` over valid `image_mask`) composed with text features before L2 normalization, across `composed`, `image`, and `text` modes.
- **Training**: InfoNCE contrastive loss with subset hard negatives, 5% linear warmup + cosine decay, and `fp16` AMP. PinPoint is strictly blocked from training. The live checkpoint comes from an earlier, shorter run: 100 steps of 4 queries at a constant learning rate of 1e-5. It has not been scored on CIRR; the published model scores Recall@1 0.426 and Recall@10 0.826 on the validation set.
- **Search**: `VectorSearch` computes vectorized inner-product similarity (`torch.topk` or `faiss.IndexFlatIP`) with tensor-based reference exclusion and optional subset whitelisting.

## Quick Start

### Local Unit Tests
```bash
pip install -r training/requirements-train.txt
python -m pytest -v tests

npm test        # TypeScript retrieval & evaluation unit tests
```

### Train & Evaluate on Kaggle
1. Upload or import `notebooks/kaggle_stage0_stage1.ipynb` on Kaggle.
2. Enable **Internet** and **GPU T4**, and attach the **CIRR** dataset as Input.
3. Run all cells to clone this repo, build the Stage 0 pooler cache, run zero-shot baseline evaluation, fine-tune Stage 1, and compare before/after metrics.

## Web Demo Deployment

The React + Express demo (`server.ts`, `src/`) runs without a GPU or model file.

```bash
npm ci
npm run build
npm start        # serves dist/ on http://localhost:3000 (works on Windows, macOS and Linux)
```

- `PORT` and `HOST` come from the environment (default `0.0.0.0:3000`).
- `Dockerfile` builds the same app in a container.
- `render.yaml` deploys it on Render's free web service: push the repo, then choose **New → Blueprint** on Render.
- **Search** takes a photo, a sketch, text, or a mix, and works out the query mode from that. The search is kept in the URL (`?q=...&photo=...`), so Back, refresh and sharing work. Uploads and sketches stay in the browser tab and are never written to the link.
- **Draw a sketch** opens a panel beside the results. The app searches after every stroke, one search at a time, and always for the newest drawing. **Looks like** shows what the model thinks the drawing is; picking the right word improves the results. When a search holds only sketches, the app adds "a photo of" before the words.
- Text, photo and photo + text searches use the fine-tuned model as it is. A search with a drawing adds one step in the Space: it subtracts the average drawing from the query, because the model otherwise puts all line drawings close together and returns doodles. On 636 test drawings, the hits in the top 10 went from 0.07 to 2.44, and to 5.34 with the right word added. `hf-space/README.md` explains the method and the test.
- Uploaded photos are references only. Results always come from the 2,037 images in the Space gallery, which **Browse** shows.
- The Search page sends retrieval queries to the Hugging Face Space through `/api/hf-retrieve`. Set `HF_SPACE_URL` to use another Space; the default is `https://amno-o-photo-asset-finder.hf.space`.
- The Search page has an optional **Improve text** button. It sends the text box to an LLM that rewrites it into a clearer sentence. It only changes the text; the ranking still comes from BGE-VL on Hugging Face Space. It needs `LLM_API_KEY` (free key from Groq: `https://console.groq.com/keys`). Locally, copy `.env.example` to `.env` and paste the key there (the server reads `.env` on start; the file is ignored by git). On Render, add it in the Environment tab. Defaults: `LLM_MODEL=openai/gpt-oss-120b` and `LLM_API_URL=https://api.groq.com/openai/v1/chat/completions`. Any OpenAI-compatible endpoint works. Without the key, the button shows a short setup message.
- The **Research → Dataset** page (PinPoint EDA) appears only when a file exists in `data/pinpoint-dataset/`. On a public host that folder is absent, so the page stays hidden and the licensed data stays private.

## API Contract

See [`docs/API.md`](docs/API.md) for the web app endpoints and the Hugging Face Space
retrieval endpoint. The Space source lives in [`hf-space/`](hf-space/).
