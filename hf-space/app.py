"""Photo Asset Finder demo on Hugging Face Spaces.

One request: reference image(s) + text instruction -> ranked gallery images.

Model: BAAI/BGE-VL-large fine-tuned on CIRR (retriever.pt, see build_index.py).
Search: FAISS IndexFlatIP over the 768-d gallery embeddings in gallery/index.faiss.
Images stay on their public CDN URLs; the Space does not store licensed images.

Two entry points share the same retrieval code:
- retrieve: the Gradio UI (example query or uploaded files).
- retrieve_api: a JSON-string API used by the Photo Asset Finder web app, so the
  web server can send reference images as base64 data URLs in one call.
"""
import base64
import binascii
import json
import os
import tempfile
import time
import urllib.request
import uuid
from pathlib import Path

import faiss
import gradio as gr
import torch
from PIL import Image

from src.models.bge_retriever import BGERetriever
from src.sketch import SketchSearch, crop_to_ink, unit

BASE = Path(__file__).resolve().parent
MODEL_NAME = "BAAI/BGE-VL-large"
MODEL_REVISION = "7cd5a17978ca37a05a37f35b541e41e6cc50f9c3"
FUSION = "mean"
CHECKPOINT = Path(os.environ.get("MODEL_CHECKPOINT", BASE / "model" / "retriever.pt"))
# Free Spaces have a 1 GB repo limit, so the 1.7 GB checkpoint lives in a model repo
# and is downloaded on first use (set MODEL_REPO in the Space variables).
MODEL_REPO = os.environ.get("MODEL_REPO", "AmnO-O/photo-asset-finder-model")
MODEL_FILE = os.environ.get("MODEL_FILE", "retriever.pt")
CUSTOM = "Custom upload (use the file picker below)"
CACHE_DIR = Path(tempfile.gettempdir()) / "paf-hf-gallery"

GALLERY = json.loads((BASE / "gallery" / "gallery.json").read_text(encoding="utf-8"))
IMAGE_BY_ID = {img["id"]: img for img in GALLERY["images"]}
EXAMPLE_BY_LABEL = {ex["label"]: ex for ex in GALLERY["examples"]}
STATE = {}


def resolve_checkpoint() -> Path:
    if CHECKPOINT.is_file():
        return CHECKPOINT
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo_id=MODEL_REPO, filename=MODEL_FILE))


def load():
    """Load the model and the FAISS index once per Space process."""
    if "model" not in STATE:
        checkpoint = resolve_checkpoint()
        model = BGERetriever.from_pretrained(MODEL_NAME, MODEL_REVISION, device="cpu", fusion=FUSION)
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        model.eval()
        STATE["model"] = model
        STATE["index"] = faiss.read_index(str(BASE / "gallery" / "index.faiss"))
        vectors = STATE["index"].reconstruct_n(0, STATE["index"].ntotal)
        STATE["sketch"] = SketchSearch(BASE / "gallery" / "sketch.npz", vectors)
    return STATE


def fetch_image(image_id: str) -> str:
    """Download a gallery image to a temp folder for use as a reference input."""
    info = IMAGE_BY_ID[image_id]
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    dest = CACHE_DIR / f"{image_id}.jpg"
    if not dest.is_file() or dest.stat().st_size == 0:
        req = urllib.request.Request(info["url"], headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            dest.write_bytes(resp.read())
    return str(dest)


def error_html(message: str) -> str:
    return f'<p class="paf-error">{message}</p>'


def decode_data_urls(items) -> list[str]:
    """Write base64 image data URLs to temp files and return their paths."""
    paths = []
    for item in (items or [])[:2]:
        if not isinstance(item, str) or not item.startswith("data:"):
            raise ValueError("Each reference image must be a data URL")
        header, _, data = item.partition(",")
        mime = header[5:].split(";")[0].strip() or "image/jpeg"
        ext = {"image/png": "png", "image/webp": "webp"}.get(mime, "jpg")
        try:
            raw = base64.b64decode(data, validate=False)
        except (binascii.Error, ValueError) as exc:
            raise ValueError("Reference image is not valid base64") from exc
        if not raw:
            raise ValueError("Reference image is empty")
        dest = Path(tempfile.gettempdir()) / f"paf-ref-{uuid.uuid4().hex}.{ext}"
        dest.write_bytes(raw)
        paths.append(str(dest))
    return paths


def sketch_query(state, ref_paths, is_sketch, tokens, count):
    """Rank the gallery for a query with at least one drawing. See src/sketch.py."""
    model, search = state["model"], state["sketch"]
    for path, drawn in zip(ref_paths, is_sketch):
        if drawn:
            with Image.open(path) as image:
                cropped = crop_to_ink(image)
            cropped.save(path)
    pixels = model.pixels(ref_paths)
    images = unit(model.backbone.get_image_features(pixel_values=pixels).float().cpu().numpy())
    text = None if tokens is None else model.encode_query(None, tokens, mode="text")[0].float().cpu().numpy()
    scores, rows = search.rank(search.query(images, is_sketch, text), count)
    return scores, rows, search.guess(images[is_sketch.index(True)])


def run_query(ref_paths, instruction, mode, top_k, example=None, is_sketch=()):
    """Encode one query, search the gallery and return the HTML result grid.

    is_sketch tells for each reference image whether a person drew it.
    """
    start = time.perf_counter()
    instruction = (instruction or "").strip()
    exclude = set(example["reference_ids"]) if example is not None else set()

    if mode not in {"composed", "image", "text"}:
        return error_html("Mode must be composed, image or text.")
    if mode == "text" and not instruction:
        return error_html("Text mode needs a text instruction.")
    if mode != "text" and not ref_paths:
        return error_html("Choose an example query or upload 1-2 reference images.")
    if mode == "composed" and not instruction:
        return error_html("Composed mode needs a text instruction. Use Image only if you have no text.")

    try:
        k = int(top_k)
    except (TypeError, ValueError):
        k = 8
    k = max(1, min(50, k))

    state = load()
    model, index = state["model"], state["index"]
    try:
        with torch.inference_mode():
            tokens = None if mode == "image" else model.tokens([instruction])
            fetch_n = min(index.ntotal, k + len(exclude))
            guesses = []
            if mode != "text" and any(is_sketch):
                scores, rows, guesses = sketch_query(state, ref_paths, is_sketch, tokens, fetch_n)
            else:
                if mode == "text":
                    query = model.encode_query(None, tokens, mode="text")
                else:
                    pixels = model.pixels(ref_paths)
                    mask = torch.ones(1, len(ref_paths), dtype=torch.bool)
                    query = model.encode_query(pixels[None], tokens, mask, mode)
                found_scores, found_rows = index.search(query.float().cpu().numpy().astype("float32"), fetch_n)
                scores, rows = found_scores[0], found_rows[0]
    except Exception as exc:
        return error_html(f"Retrieval failed: {exc}")

    ranked = [
        (idx, float(score))
        for idx, score in zip(rows, scores)
        if GALLERY["images"][int(idx)]["id"] not in exclude
    ][:k]
    elapsed = time.perf_counter() - start
    if not ranked:
        return error_html("No results after filtering the reference images.")

    cards = []
    for rank, (idx, score) in enumerate(ranked, start=1):
        img = GALLERY["images"][int(idx)]
        tag = ""
        if example is not None:
            role = next((r["role"] for r in img["roles"] if r["query_id"] == example["id"]), None)
            if role in {"positive", "negative"}:
                tag = f'<span class="paf-tag paf-{role}">{role} (sample)</span>'
        cards.append(
            f'<div class="paf-card" data-id="{img["id"]}" data-score="{score:.3f}" data-url="{img["url"]}">'
            f'<img src="{img["url"]}" alt="{img["id"]}" referrerpolicy="no-referrer" loading="lazy"/>'
            f'<div class="paf-meta"><b>#{rank}</b><span class="paf-score">{score:.3f}</span>{tag}'
            f'<div class="paf-id">{img["id"][:12]}...</div></div></div>'
        )
    used = f"example {example['id']}" if example is not None else "uploaded image(s)"
    header = (
        f'<p class="paf-summary" data-gallery="{index.ntotal}" data-guesses="{"|".join(guesses)}">'
        f"mode <b>{mode}</b> - {used} - {len(ranked)} results of {index.ntotal} indexed - {elapsed:.2f} s</p>"
    )
    return header + '<div class="paf-grid">' + "".join(cards) + "</div>"


def retrieve(example_label, ref_files, instruction, mode, top_k):
    """Gradio UI entry point."""
    instruction = (instruction or "").strip()
    example = EXAMPLE_BY_LABEL.get(example_label)
    try:
        if example is not None:
            ref_paths = [fetch_image(image_id) for image_id in example["reference_ids"]]
            if not instruction:
                instruction = example["instruction"]
        else:
            ref_paths = [p for p in (ref_files or []) if p][:2]
    except Exception as exc:  # network error on the example reference image
        return error_html(f"Could not download the example reference image: {exc}. Upload an image instead.")
    return run_query(ref_paths, instruction, mode, top_k, example)


def retrieve_api(payload_json):
    """JSON-string entry point used by the web app adapter.

    Input JSON: {"refs": ["data:image/jpeg;base64,..."], "instruction": "...",
                 "mode": "composed|image|text", "top_k": 8, "sketches": [false]}
    "sketches" is optional: true for each reference image that is a drawing.
    """
    ref_paths = []
    try:
        payload = json.loads(payload_json or "{}")
        ref_paths = decode_data_urls(payload.get("refs") or [])
        flags = payload.get("sketches") or []
        is_sketch = [bool(flag) for flag in flags[: len(ref_paths)]] + [False] * (len(ref_paths) - len(flags))
        return run_query(
            ref_paths,
            payload.get("instruction", ""),
            payload.get("mode", "composed"),
            payload.get("top_k", 8),
            is_sketch=is_sketch,
        )
    except Exception as exc:
        return error_html(f"Invalid request: {exc}")
    finally:
        # A person who draws sends one image per stroke, so do not let them pile up.
        for path in ref_paths:
            Path(path).unlink(missing_ok=True)


# CPU is the default: one query takes about 5-15 s and there is no GPU quota.
# ZeroGPU hardware needs at least one @spaces.GPU function at startup, otherwise
# the runtime stops with "No @spaces.GPU function detected". On that hardware we
# register a placeholder that is never called, and requests stay on CPU. Set the
# Space variable USE_ZEROGPU=1 to run the real functions on the GPU instead
# (each call reserves GPU_DURATION seconds of the visitor's small daily quota).
USE_ZEROGPU = os.environ.get("USE_ZEROGPU", "0") == "1"
GPU_DURATION = int(os.environ.get("GPU_DURATION", "15"))
if os.environ.get("SPACES_ZERO_GPU", "0") == "1":
    import spaces

    @spaces.GPU(duration=GPU_DURATION)
    def _zerogpu_placeholder():
        return None

    if USE_ZEROGPU:
        retrieve = spaces.GPU(duration=GPU_DURATION)(retrieve)
        retrieve_api = spaces.GPU(duration=GPU_DURATION)(retrieve_api)


def on_example(label):
    example = EXAMPLE_BY_LABEL.get(label)
    return gr.update(value=example["instruction"]) if example is not None else gr.update()


CSS = """
.paf-summary { color:#555; font-size:0.9rem; margin:0 0 8px; }
.paf-error { color:#b00020; font-weight:600; }
.paf-grid { display:grid; grid-template-columns:repeat(auto-fill, minmax(170px, 1fr)); gap:12px; }
.paf-card { border:1px solid #e2e2e8; border-radius:10px; overflow:hidden; background:#fff; }
.paf-card img { width:100%; aspect-ratio:1/1; object-fit:cover; display:block; }
.paf-meta { padding:6px 8px; font-size:0.8rem; display:flex; flex-wrap:wrap; gap:6px; align-items:center; }
.paf-score { color:#9a6700; font-weight:600; }
.paf-id { width:100%; color:#777; font-family:monospace; }
.paf-tag { font-size:0.7rem; padding:1px 6px; border-radius:999px; }
.paf-positive { background:#e6f4ea; color:#1e7b34; }
.paf-negative { background:#fdecea; color:#b3261e; }
"""

with gr.Blocks(title="Photo Asset Finder - Composed Image Retrieval") as demo:
    gr.Markdown(
        "# Photo Asset Finder: composed image retrieval\n"
        "Fine-tuned **BAAI/BGE-VL-large** (CIRR validation: Recall@1 0.426, Recall@5 0.734, Recall@10 0.826) "
        "with a **FAISS** flat inner-product index over 37 gallery images from the PinPoint sample set. "
        "Give one or two reference images plus a text instruction that says what to change. "
        "Pick an example query to load its reference image and instruction, or upload your own."
    )
    with gr.Row():
        with gr.Column(scale=4):
            example = gr.Dropdown(
                [CUSTOM] + [ex["label"] for ex in GALLERY["examples"]],
                value=CUSTOM,
                label="Example query (optional)",
            )
            refs = gr.File(
                label="Reference images (1-2; ignored when an example is chosen)",
                file_count="multiple",
                file_types=["image"],
                type="filepath",
            )
            instruction = gr.Textbox(label="Text instruction", placeholder="e.g. Change this to deep navy", lines=2)
            mode = gr.Radio(["composed", "image", "text"], value="composed", label="Mode")
            top_k = gr.Slider(1, 50, value=20, step=1, label="Top K")
            button = gr.Button("Retrieve", variant="primary")
        with gr.Column(scale=6):
            output = gr.HTML("<p class='paf-summary'>Results appear here.</p>")

    example.change(on_example, inputs=example, outputs=instruction)
    button.click(retrieve, inputs=[example, refs, instruction, mode, top_k], outputs=output, api_name="retrieve")
    instruction.submit(retrieve, inputs=[example, refs, instruction, mode, top_k], outputs=output)

    # Hidden JSON entry point for other apps (Photo Asset Finder web adapter).
    api_payload = gr.Textbox(value="", visible=False)
    api_output = gr.HTML(value="", visible=False)
    api_button = gr.Button(visible=False)
    api_button.click(retrieve_api, inputs=[api_payload], outputs=[api_output], api_name="retrieve_api")

if __name__ == "__main__":
    mode = "ZeroGPU (reserve " + str(GPU_DURATION) + "s)" if USE_ZEROGPU else "CPU (no GPU quota)"
    print(f"Runtime: {mode}", flush=True)
    # Load the model once at startup (CPU work, outside the GPU reservation).
    try:
        load()
    except Exception as exc:  # fall back to lazy loading inside run_query
        print(f"Startup preload skipped: {exc}", flush=True)
    demo.launch(css=CSS)
