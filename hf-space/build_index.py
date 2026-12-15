"""Build the gallery FAISS index for the Hugging Face Space.

Run from the workspace root:

    python hf-space/build_index.py

By default the model checkpoint and the sample data are read from the Python
project (change with --project or the CR_PROJECT_DIR environment variable):

    <project>/kaggle_results/project/artifacts/retriever.pt
    <project>/sample_dataset/samples.json
    <project>/sample_dataset/images

The gallery holds every distinct image in the sample annotations. Images stay
remote (Pinterest CDN URLs); only the vectors are stored here.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import faiss
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
# The Python training project sits next to this repository by default
# (~/Documents/APCS/Information Retrieval/project). Override with CR_PROJECT_DIR.
DEFAULT_PROJECT = Path(os.environ.get("CR_PROJECT_DIR") or Path.home() / "Documents" / "APCS" / "Information Retrieval" / "project")
sys.path.insert(0, str(ROOT))

from src.models.bge_retriever import BGERetriever  # noqa: E402

MODEL_NAME = "BAAI/BGE-VL-large"
MODEL_REVISION = "7cd5a17978ca37a05a37f35b541e41e6cc50f9c3"
FUSION = "mean"


def load_model(checkpoint: Path, device: str = "cpu") -> BGERetriever:
    model = BGERetriever.from_pretrained(MODEL_NAME, MODEL_REVISION, device=device, fusion=FUSION)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])
    model.eval()
    return model


def collect_gallery(samples):
    images = {}
    examples = []

    def add(entry, query_id, role):
        sig = entry["signature"]
        if sig not in images:
            images[sig] = {
                "id": sig,
                "url": entry["cdn_url"],
                "local_file": entry["local_file"],
                "roles": [],
            }
        images[sig]["roles"].append({"query_id": query_id, "role": role})

    for sample in samples:
        qid = sample["query_id"]
        refs = []
        for entry in sample.get("query_images", []):
            add(entry, qid, "reference")
            refs.append(entry["signature"])
        for entry in sample.get("positive_images_sample", []):
            add(entry, qid, "positive")
        for entry in sample.get("negative_images_sample", []):
            add(entry, qid, "negative")
        examples.append(
            {
                "id": qid,
                "label": f"{qid} - {sample['instruction']}",
                "instruction": sample["instruction"],
                "reference_ids": refs,
                "category": sample.get("category", ""),
            }
        )
    return images, examples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default=DEFAULT_PROJECT, help="Python project folder with the checkpoint and sample data")
    parser.add_argument("--checkpoint", default=None, help="Default: <project>/kaggle_results/project/artifacts/retriever.pt")
    parser.add_argument("--samples", default=None, help="Default: <project>/sample_dataset/samples.json")
    parser.add_argument("--images", default=None, help="Default: <project>/sample_dataset/images")
    parser.add_argument("--out", default=str(ROOT / "gallery"))
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    project = Path(args.project)
    checkpoint = Path(args.checkpoint) if args.checkpoint else project / "kaggle_results" / "project" / "artifacts" / "retriever.pt"
    samples_path = Path(args.samples) if args.samples else project / "sample_dataset" / "samples.json"
    images_root = Path(args.images) if args.images else project / "sample_dataset" / "images"

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    samples = json.loads(samples_path.read_text(encoding="utf-8"))
    images, examples = collect_gallery(samples)
    ids = sorted(images)
    paths = [str(images_root / images[i]["local_file"]) for i in ids]

    model = load_model(checkpoint)
    chunks = []
    with torch.inference_mode():
        for start in range(0, len(paths), args.batch_size):
            batch = paths[start : start + args.batch_size]
            embeddings, _ = model.gallery_features(model.pixels(batch))
            chunks.append(embeddings.float().cpu())
    matrix = torch.cat(chunks).numpy().astype(np.float32)
    norms = np.linalg.norm(matrix, axis=1)
    if norms.min() < 0.9 or norms.max() > 1.1:
        raise ValueError(f"Gallery embeddings are far from unit length: {norms.min():.4f}..{norms.max():.4f}")

    index = faiss.IndexFlatIP(matrix.shape[1])
    index.add(matrix)
    faiss.write_index(index, str(out / "index.faiss"))

    meta = {
        "model": MODEL_NAME,
        "revision": MODEL_REVISION,
        "fusion": FUSION,
        "checkpoint": "model/retriever.pt",
        "dim": int(matrix.shape[1]),
        "count": len(ids),
        "images": [images[i] for i in ids],
        "examples": examples,
    }
    (out / "gallery.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"wrote {len(ids)} vectors of dim {matrix.shape[1]} to {out / 'index.faiss'}")
    print(f"examples: {[e['id'] for e in examples]}")


if __name__ == "__main__":
    main()
