---
title: Photo Asset Finder
emoji: 🖼️
colorFrom: yellow
colorTo: gray
sdk: gradio
sdk_version: 6.33.1
app_file: app.py
pinned: false
license: mit
short_description: Composed image retrieval with fine-tuned BGE-VL and FAISS
---

# Photo Asset Finder - composed image retrieval

Single-request demo of a fine-tuned `BAAI/BGE-VL-large` retriever with a FAISS
index.

- **Model:** `BAAI/BGE-VL-large` at revision `7cd5a17978ca37a05a37f35b541e41e6cc50f9c3`,
  fine-tuned on CIRR (projection-only training, 100 steps). The 1.7 GB checkpoint
  lives in the model repo set by the `MODEL_REPO` variable
  (`<owner>/photo-asset-finder-model`, file `retriever.pt`) because a free Space is
  limited to 1 GB of repo storage, and `app.py` downloads it on first use.
- **Accuracy:** the published model, before this training, scored Recall@1 0.426,
  Recall@5 0.734 and Recall@10 0.826 on the 4,181-query CIRR validation set. The
  fine-tuned checkpoint has not been scored on it. The training changed its two
  projection layers by only 0.5% and 0.7%.
- **Search:** `faiss.IndexFlatIP` over 2,037 gallery images (768-d, unit length):
  the 37 PinPoint sample images plus 2,000 random PinPoint images. Images stay
  on their public CDN URLs; no licensed image files are stored in this Space.
- **Modes:** `composed` (reference images + text), `image` (reference images
  only), `text` (text only).
- **Sketches:** a reference image can be marked as a drawing. See "Sketch search" below.

## Files

- `app.py` - Gradio app. `retrieve` is the UI entry point and `retrieve_api`
  takes one JSON string (base64 reference images + instruction + mode + top K)
  for the Photo Asset Finder web adapter. Both share `run_query`: encode the
  query, search FAISS, return the top K cards with `data-id`, `data-score`,
  `data-url` attributes.
- `build_index.py` - builds `gallery/index.faiss` and `gallery/gallery.json`
  from the sample annotations and images. Run it from the repository root (it
  reads the checkpoint and images from the Python project, override with
  `--project` or `CR_PROJECT_DIR`):

  ```bash
  python hf-space/build_index.py
  ```

- `build_sketch.py` - builds `gallery/sketch.npz` for the sketch search.
- `eval_sketch.py` - measures the sketch search.
- `src/sketch.py` - the sketch search. It needs only NumPy and Pillow.
- `upload_space.py` - uploads the checkpoint to the model repo (created on the
  first run), uploads this folder into the existing Space, and sets the
  `USE_ZEROGPU=0` and `MODEL_REPO` variables (needs `HF_TOKEN` with write
  access in `hf-space/.env`). Create the Space in the web UI first with the
  Blank Gradio template and hardware `ZeroGPU (Free)`: creating a Gradio Space
  on CPU through the API needs a PRO plan (HTTP 402), while ZeroGPU is free.
- `src/models/` - copies of `BGERetriever` and `MultiImageFusion` from the
  project.

## Sketch search

The model puts every line drawing in one corner of its space, whatever it shows.
A plain search with a drawing therefore returns the doodles of the gallery. For a
query with a drawing, `src/sketch.py`:

1. crops the drawing to its lines,
2. subtracts the average drawing (`style`) from it, and the average photo and the
   average caption from the photos and the words,
3. adds the words with weight `TEXT_WEIGHT`, and ranks the gallery by cosine similarity,
4. compares the drawing with a list of words for "Looks like" (`data-guesses`).

The model and `index.faiss` do not change, and queries without a drawing never use
this code. The averages come from human drawings of Google's Quick, Draw! dataset
(CC BY 4.0). Only the numbers are stored, no drawings. Rebuild them after a new
checkpoint:

```bash
python hf-space/build_sketch.py --checkpoint path/to/retriever.pt
python hf-space/eval_sketch.py --checkpoint path/to/retriever.pt
```

The second script tests 636 other drawings (159 subjects):

| Query | Hits in the top 10 | Different photos shown |
| --- | --- | --- |
| Drawing, plain model | 0.07 | 70 |
| Drawing, style removed | 2.44 | 1,301 |
| Drawing + right word | 5.34 | 1,353 |

The first "Looks like" word is right for 47% of the drawings, and the right word is among
the five shown for 74%. The gallery has no labels, so a hit is a photo that is also among the
20 best for the text "a photo of a <subject>". Use the numbers to compare settings, not as an
absolute accuracy.

## Diverse gallery (2,000 images: 37 sample + 1,963 extra PinPoint images)

The sample gallery has only 37 images. By default the script adds 1,963 random
PinPoint images to make a 2,000-image gallery:

```bash
python hf-space/build_index.py --extra-count 1963 --extra-seed 42 --device auto
```

Use `--extra-count 0` for the 37-image sample gallery only.

What the script does:

- Reads `pinpoint-dataset/index_signatures.txt` (109,600 signatures, 37 already in
  the sample), drops duplicates, shuffles with `random.Random(42)` and takes the
  first valid images. Same seed = same 1,963 images.
- Validates each URL (`https://i.pinimg.com/736x/aa/bb/cc/<sig>.jpg`): HTTP 200,
  image type, 4 KB..15 MB, opens with PIL, at least 64x64 pixels. Good images are
  cached in the system temp folder (`--extra-cache`).
- Encodes sample + extra images with the fine-tuned model and writes
  `gallery/index.faiss` and `gallery/gallery.json` (`count` and an `extra` block
  with source, seed, accepted ids, candidates tried).

On a Kaggle notebook with GPU, encoding is fast; most of the time goes to
downloading and checking about 2,000 URLs. With `--device auto` (default) the script
uses every visible GPU: on Kaggle "GPU T4 x2" it puts one model copy on each
T4 and splits the images between them. Use `--gpus 1` to use only one GPU.
In a Kaggle notebook (Internet on, GPU on). The repo already ships
`pinpoint-data/` (signatures and the 37-image sample), so only the checkpoint is
downloaded from the Hugging Face model repo:

```python
!git clone https://github.com/AmnO-O/Photo-Asset-Finder.git
!pip install -q -r Photo-Asset-Finder/hf-space/requirements.txt
from huggingface_hub import hf_hub_download
hf_hub_download("AmnO-O/photo-asset-finder-model", "retriever.pt", local_dir="/kaggle/working")
!python Photo-Asset-Finder/hf-space/build_index.py --device cuda \
    --checkpoint /kaggle/working/retriever.pt \
    --extra-count 1963 --extra-seed 42 \
    --extra-cache /kaggle/working/extra-images \
    --out /kaggle/working/gallery
```

Do not type angle-bracket placeholders such as `<dataset>` in a shell command:
bash reads `<dataset>` as an input file redirect and fails with
`dataset: No such file or directory`.

Then copy the two output files into `hf-space/gallery/` and upload the Space
(`python hf-space/upload_space.py --skip-checkpoint`).
The images are not stored: only vectors (2,000 x 768 floats, about 6 MB) and the
PinPoint CDN URLs.

## Hardware

The Space runs on CPU by default (`USE_ZEROGPU=0`): one query takes about
5-15 s and there is no GPU quota. The model is loaded once at startup, so this
CPU work is not part of any request.

ZeroGPU hardware refuses to start without a `@spaces.GPU` function, so `app.py`
registers a small unused placeholder there and keeps the real functions on CPU.
Set the Space variable `USE_ZEROGPU=1` to run `retrieve` and `retrieve_api` on
the GPU instead. Each ZeroGPU call reserves `GPU_DURATION` seconds (default 15)
of the visitor's small daily quota before it runs, and guests get only about
2 minutes per day, so quota errors are common. Do not use `SPACES_ZERO_GPU` for
this switch: Hugging Face sets it to `1` by itself on ZeroGPU hardware.

## Licence

The retriever checkpoint was trained on CIRR annotations. PinPoint is used for
evaluation only. Gallery images are shown from their public CDN URLs and are
not redistributed here.
