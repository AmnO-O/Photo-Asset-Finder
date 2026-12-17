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

Extra diverse images (default 1,963, so 37 sample + 1,963 extra = 2,000):

    python hf-space/build_index.py --extra-count 1963 --extra-seed 42
    python hf-space/build_index.py --extra-count 0     # sample gallery only (37)

  - Reads the PinPoint gallery signatures (default
    <project>/pinpoint-dataset/index_signatures.txt, one 32-hex signature per
    line; override with --gallery-signatures).
  - Drops signatures that are already in the sample gallery (no duplicates).
  - Shuffles the rest with random.Random(seed) and takes the first valid ones,
    so the same seed and signature file always give the same sample.
  - Validates each URL (https://i.pinimg.com/736x/aa/bb/cc/<sig>.jpg): HTTP 200,
    image content type, 4 KB..15 MB, opens with PIL and at least 64x64 pixels.
    Good images are cached in --extra-cache (default: system temp folder).
  - Encodes them with the same model and appends the vectors to index.faiss.
    gallery.json gets the new entries (roles: []) and an "extra" block that
    records the source, seed, accepted ids and how many candidates were tried.

GPU: --device auto (default) uses CUDA when torch.cuda.is_available(), and uses
all visible GPUs (for example Kaggle "GPU T4 x2"). --gpus N limits the count
and --device cpu forces CPU. With 2 GPUs, one model copy sits on each GPU and
the image list is split between them; the vectors are joined back in order.
"""
import argparse
import concurrent.futures
import io
import json
import os
import random
import sys
import tempfile
import urllib.request
from pathlib import Path

import faiss
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent
# The Python training project sits next to this repository by default
# (~/Documents/APCS/Information Retrieval/project). Override with CR_PROJECT_DIR.
DEFAULT_PROJECT = Path(os.environ.get("CR_PROJECT_DIR") or Path.home() / "Documents" / "APCS" / "Information Retrieval" / "project")
sys.path.insert(0, str(ROOT))

from src.models.bge_retriever import BGERetriever  # noqa: E402

MODEL_NAME = "BAAI/BGE-VL-large"
MODEL_REVISION = "7cd5a17978ca37a05a37f35b541e41e6cc50f9c3"
FUSION = "mean"
USER_AGENT = "PhotoAssetFinder-GalleryBuilder/1.0 (+https://github.com/AmnO-O/Photo-Asset-Finder)"
MIN_BYTES = 4096
MAX_BYTES = 15 * 1024 * 1024
MIN_PIXELS = 64


def resolve_devices(name: str, gpu_count: int = 0) -> list[str]:
    """Map --device/--gpus to torch devices. CUDA uses every visible GPU unless gpu_count limits it."""
    if name == "cpu":
        return ["cpu"]
    if name == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda was requested, but CUDA is not available")
    if name == "auto" and not torch.cuda.is_available():
        return ["cpu"]
    available = torch.cuda.device_count()
    if available == 0:
        raise SystemExit("--device cuda was requested, but CUDA is not available")
    use = available if gpu_count <= 0 else min(gpu_count, available)
    return [f"cuda:{i}" for i in range(use)]


def load_models(checkpoint: Path, devices: list[str]) -> list[BGERetriever]:
    """Load one model copy per device (one copy on CPU, one per GPU)."""
    models = []
    for device in devices:
        model = BGERetriever.from_pretrained(MODEL_NAME, MODEL_REVISION, device=device, fusion=FUSION)
        state = torch.load(checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        model.eval()
        models.append(model)
    return models


def _encode_chunk(model: BGERetriever, paths: list[str], batch_size: int) -> torch.Tensor:
    chunks = []
    with torch.inference_mode():
        for start in range(0, len(paths), batch_size):
            batch = paths[start : start + batch_size]
            embeddings, _ = model.gallery_features(model.pixels(batch))
            chunks.append(embeddings.float().cpu())
    return torch.cat(chunks) if chunks else torch.zeros((0, 768), dtype=torch.float32)


def encode_paths(models: list[BGERetriever], paths, batch_size: int) -> np.ndarray:
    """Encode local image files into L2-normalised gallery vectors (float32).

    One model: plain loop. Several models (multi-GPU): split the paths into
    contiguous shards, encode one shard per GPU in parallel, join in order.
    """
    if not paths:
        return np.zeros((0, 768), dtype=np.float32)
    if len(models) == 1:
        matrix = _encode_chunk(models[0], paths, batch_size).numpy().astype(np.float32)
    else:
        per = -(-len(paths) // len(models))
        shards = [paths[i * per : (i + 1) * per] for i in range(len(models))]
        results: list = [None] * len(models)

        def work(i: int):
            with torch.cuda.device(models[i].device):
                results[i] = _encode_chunk(models[i], shards[i], batch_size)

        with concurrent.futures.ThreadPoolExecutor(max_workers=len(models)) as executor:
            list(executor.map(work, range(len(models))))
        matrix = torch.cat(results).numpy().astype(np.float32)
    norms = np.linalg.norm(matrix, axis=1)
    if norms.min() < 0.9 or norms.max() > 1.1:
        raise ValueError(f"Gallery embeddings are far from unit length: {norms.min():.4f}..{norms.max():.4f}")
    return matrix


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


def signature_url(signature: str) -> str:
    """Pinterest CDN URL for a PinPoint signature, same pattern as samples.json."""
    return f"https://i.pinimg.com/736x/{signature[0:2]}/{signature[2:4]}/{signature[4:6]}/{signature}.jpg"


def read_signatures(path: Path) -> list[str]:
    sigs = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        sig = line.strip().lower()
        if len(sig) == 32 and all(c in "0123456789abcdef" for c in sig):
            sigs.add(sig)
    return sorted(sigs)


def image_data_ok(data: bytes) -> bool:
    if len(data) < MIN_BYTES or len(data) > MAX_BYTES:
        return False
    try:
        with Image.open(io.BytesIO(data)) as im:
            width, height = im.size
            im.verify()
    except Exception:
        return False
    return width >= MIN_PIXELS and height >= MIN_PIXELS


def fetch_extra_image(signature: str, cache_dir: Path, timeout: float):
    """Download and validate one image. Returns the cached file path, or None."""
    dest = cache_dir / f"{signature}.jpg"
    if dest.is_file() and image_data_ok(dest.read_bytes()):
        return dest
    url = signature_url(signature)
    try:
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(request, timeout=timeout) as resp:
            if resp.status != 200:
                return None
            content_type = (resp.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            if not (content_type.startswith("image/") or content_type == "application/octet-stream"):
                return None
            data = resp.read(MAX_BYTES + 1)
    except Exception:
        return None
    if not image_data_ok(data):
        return None
    dest.write_bytes(data)
    return dest


def download_extra_images(pool: list[str], cache_dir: Path, count: int, workers: int, timeout: float):
    """Walk the shuffled pool in fixed-size chunks; keep the first `count` valid images."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    accepted: list[tuple[str, Path]] = []
    tried = 0
    chunk_size = max(workers * 4, 16)
    position = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        while len(accepted) < count and position < len(pool):
            chunk = pool[position : position + chunk_size]
            position += len(chunk)
            results = list(executor.map(lambda s: fetch_extra_image(s, cache_dir, timeout), chunk))
            for signature, path in zip(chunk, results):
                tried += 1
                if path is not None:
                    accepted.append((signature, path))
                    if len(accepted) == count:
                        break
            if tried % 100 < chunk_size:
                print(f"  validated {tried} candidates, {len(accepted)}/{count} accepted", flush=True)
    return accepted, tried


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default=DEFAULT_PROJECT, help="Python project folder with the checkpoint and sample data")
    parser.add_argument("--checkpoint", default=None, help="Default: <project>/kaggle_results/project/artifacts/retriever.pt")
    parser.add_argument("--samples", default=None, help="Default: <project>/sample_dataset/samples.json")
    parser.add_argument("--images", default=None, help="Default: <project>/sample_dataset/images")
    parser.add_argument("--out", default=str(ROOT / "gallery"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--gpus", type=int, default=0, help="Max CUDA GPUs to use (0 = all visible; e.g. 1 on Kaggle GPU T4 x2 to save memory)")
    parser.add_argument("--extra-count", type=int, default=1963, help="Number of extra PinPoint images to add (default 1963 = 2,000 with the 37 sample images); 0 = sample gallery only")
    parser.add_argument("--extra-seed", type=int, default=42, help="Seed for the random sample (default 42)")
    parser.add_argument("--gallery-signatures", default=None, help="Default: <project>/pinpoint-dataset/index_signatures.txt")
    parser.add_argument("--extra-cache", default=None, help="Downloaded images cache (default: system temp folder / paf-extra-gallery)")
    parser.add_argument("--workers", type=int, default=8, help="Parallel URL checks/downloads (default 8)")
    parser.add_argument("--timeout", type=float, default=20.0, help="Per-image download timeout in seconds")
    args = parser.parse_args()

    if args.extra_count < 0:
        raise SystemExit("--extra-count must be 0 or more")
    if args.batch_size < 1 or args.workers < 1:
        raise SystemExit("--batch-size and --workers must be 1 or more")

    project = Path(args.project)
    # The repo ships pinpoint-data/ (signatures, sample images, licence) so a
    # fresh clone (e.g. on Kaggle) works without the local Python project.
    repo_data = ROOT.parent / "pinpoint-data"

    def pick(explicit, project_path: Path, repo_path: Path) -> Path:
        if explicit:
            return Path(explicit)
        return project_path if project_path.exists() else repo_path

    checkpoint = Path(args.checkpoint) if args.checkpoint else project / "kaggle_results" / "project" / "artifacts" / "retriever.pt"
    samples_path = pick(args.samples, project / "sample_dataset" / "samples.json", repo_data / "sample_dataset" / "samples.json")
    images_root = pick(args.images, project / "sample_dataset" / "images", repo_data / "sample_dataset" / "images")
    signatures_path = pick(
        args.gallery_signatures,
        project / "pinpoint-dataset" / "index_signatures.txt",
        repo_data / "index_signatures.txt",
    )
    for label, path in (("checkpoint", checkpoint), ("samples", samples_path), ("images", images_root)):
        if not path.exists():
            raise SystemExit(f"{label} not found: {path}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    samples = json.loads(samples_path.read_text(encoding="utf-8"))
    images, examples = collect_gallery(samples)
    base_ids = sorted(images)
    base_paths = [str(images_root / images[i]["local_file"]) for i in base_ids]

    extra_block = None
    extra_ids: list[str] = []
    extra_paths: list[str] = []
    if args.extra_count > 0:
        if not signatures_path.is_file():
            raise SystemExit(f"gallery signatures not found: {signatures_path} (pass --gallery-signatures)")
        all_signatures = read_signatures(signatures_path)
        if not all_signatures:
            raise SystemExit(f"no valid 32-hex signatures in {signatures_path}")
        pool = [s for s in all_signatures if s not in images]  # dedupe: never add a sample image again
        random.Random(args.extra_seed).shuffle(pool)
        cache_dir = Path(args.extra_cache) if args.extra_cache else Path(tempfile.gettempdir()) / "paf-extra-gallery"
        print(
            f"extra gallery: {len(all_signatures)} signatures, {len(all_signatures) - len(pool)} already in sample, "
            f"seed {args.extra_seed}, target {args.extra_count}",
            flush=True,
        )
        accepted, tried = download_extra_images(pool, cache_dir, args.extra_count, args.workers, args.timeout)
        print(f"extra gallery: {len(accepted)} valid images after {tried} candidates", flush=True)
        if len(accepted) < args.extra_count:
            print(f"WARNING: only {len(accepted)} of {args.extra_count} requested images passed validation", flush=True)
        for signature, path in accepted:
            extra_ids.append(signature)
            extra_paths.append(str(path))
            images[signature] = {"id": signature, "url": signature_url(signature), "local_file": "", "roles": []}
        extra_block = {
            "source": signatures_path.name,
            "url_pattern": "https://i.pinimg.com/736x/aa/bb/cc/<signature>.jpg",
            "seed": args.extra_seed,
            "requested": args.extra_count,
            "accepted": len(extra_ids),
            "candidates_tried": tried,
            "pool_size": len(pool),
            "ids": extra_ids,
        }

    devices = resolve_devices(args.device, args.gpus)
    print(f"device(s): {', '.join(devices)}; encoding {len(base_paths)} sample + {len(extra_paths)} extra images", flush=True)
    models = load_models(checkpoint, devices)
    matrix = encode_paths(models, base_paths, args.batch_size)
    if extra_paths:
        matrix = np.vstack([matrix, encode_paths(models, extra_paths, args.batch_size)]).astype(np.float32)
    ids = base_ids + extra_ids
    if matrix.shape[0] != len(ids) or matrix.shape[1] != 768:
        raise ValueError(f"Matrix shape {matrix.shape} does not match {len(ids)} ids of dim 768")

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
    if extra_block is not None:
        meta["extra"] = extra_block
    (out / "gallery.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"wrote {len(ids)} vectors of dim {matrix.shape[1]} to {out / 'index.faiss'}")
    print(f"examples: {[e['id'] for e in examples]}")


if __name__ == "__main__":
    main()
