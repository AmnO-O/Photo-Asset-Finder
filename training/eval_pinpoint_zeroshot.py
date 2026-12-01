"""Run a zero-shot Stage 0 + Stage 1 benchmark on a PinPoint sample via image_attribution URLs."""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import requests
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.config import ModelConfig
from ml.indexer import PoolerCache, build_pooler_cache
from ml.pipeline import retrieve_top_c, save_pinpoint_json
from ml.retriever import BGERetriever, VectorSearch
from training.datasets import Query, RetrievalData
from training.datasets.pinpoint import normalize_query_id
from training.evaluate import evaluate_predictions


def signature_to_url(sig: str) -> str:
    """Convert a PinPoint image signature to its Pinterest CDN URL."""
    return f"https://i.pinimg.com/736x/{sig[:2]}/{sig[2:4]}/{sig[4:6]}/{sig}.jpg"


def fetch_image(sig: str, cache_dir: Path, timeout: int = 10) -> Path | None:
    """Download an image by signature from Pinterest CDN if not cached; return local path or None."""
    dest = cache_dir / f"{sig}.jpg"
    if dest.exists():
        return dest
    try:
        resp = requests.get(signature_to_url(sig), timeout=timeout, headers={"User-Agent": "Mozilla/5.0"})
        resp.raise_for_status()
        dest.write_bytes(resp.content)
        with Image.open(dest) as img:
            img.verify()
        return dest
    except Exception:
        if dest.exists():
            dest.unlink(missing_ok=True)
        return None


def build_pinpoint_sample(parquet_path: Path, cache_dir: Path, max_queries: int) -> RetrievalData:
    """Load up to max_queries PinPoint queries whose reference and positive images resolve."""
    df = pd.read_parquet(parquet_path)
    cache_dir.mkdir(parents=True, exist_ok=True)

    gallery: dict[str, Path] = {}
    queries: list[Query] = []

    for _, row in df.iterrows():
        if len(queries) >= max_queries:
            break
        refs = [str(row["query_image_signature"])]
        q2 = row.get("query_image_signature2")
        if q2 is not None and str(q2) not in ("None", "nan", ""):
            refs.append(str(q2))

        raw_pos = row["positive_candidates"] if row["positive_candidates"] is not None else []
        raw_neg = row["negative_candidates"] if row["negative_candidates"] is not None else []
        pos_sigs = [str(x) for x in raw_pos if x][:5]
        neg_sigs = [str(x) for x in raw_neg if x][:5]

        if not pos_sigs:
            continue

        ref_paths = {r: fetch_image(r, cache_dir) for r in refs}
        if not all(ref_paths.values()):
            continue

        pos_ok = []
        for s in pos_sigs:
            p = fetch_image(s, cache_dir)
            if p:
                pos_ok.append((s, p))
        if not pos_ok:
            continue

        for s, p in list(ref_paths.items()) + pos_ok:
            gallery[s] = p  # type: ignore[assignment]
        for s in neg_sigs:
            p = fetch_image(s, cache_dir)
            if p:
                gallery[s] = p

        queries.append(
            Query(
                query_id=normalize_query_id(row["query_id"]),
                reference_ids=tuple(refs),
                instruction=str(row["instruction"]),
                positive_ids=tuple(s for s, _ in pos_ok),
                negative_ids=tuple(s for s in neg_sigs if s in gallery),
                group=str(row.get("query_category", "default")),
            )
        )

    return RetrievalData(queries=queries, gallery=gallery, split="test", protocol="pinpoint")


def main():
    parser = argparse.ArgumentParser(description="Zero-shot Stage 0+1 benchmark on PinPoint")
    parser.add_argument("--parquet", default="data/pinpoint-dataset/pinpoint_licensed.parquet")
    parser.add_argument("--attr", default="data/pinpoint-dataset/image_attribution.json")
    parser.add_argument("--cache-dir", default="data/pinpoint-dataset/_cache_images")
    parser.add_argument("--pooler-dir", default="checkpoints/pooler_cache_pinpoint_zs")
    parser.add_argument("--checkpoint", default="", help="Optional Stage 1 checkpoint path")
    parser.add_argument("--output-json", default="checkpoints/pinpoint_zs_results.json")
    parser.add_argument("--output-csv", default="checkpoints/pinpoint_zs_metrics.csv")
    parser.add_argument("--max-queries", type=int, default=5)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    print(f"Preparing up to {args.max_queries} PinPoint queries...")
    data = build_pinpoint_sample(Path(args.parquet), Path(args.cache_dir), args.max_queries)
    print(f"Loaded {len(data.queries)} queries and {len(data.gallery)} gallery images.")
    if not data.queries:
        print("No valid queries resolved. Exiting.")
        return

    mcfg = ModelConfig()
    print(f"Loading {mcfg.name} on {args.device}...")
    model = BGERetriever.from_pretrained(mcfg.name, mcfg.revision, device=args.device, fusion=mcfg.fusion)
    if args.checkpoint:
        from training.train_stage1 import restore_checkpoint
        restore_checkpoint(args.checkpoint, model)
        print(f"Restored Stage 1 checkpoint: {args.checkpoint}")

    dtype = "float16" if args.device.startswith("cuda") else "float32"
    build_pooler_cache(
        model, data.gallery, args.pooler_dir, batch_size=8, dtype=dtype
    )
    pooler_cache = PoolerCache(args.pooler_dir)
    out = retrieve_top_c(
        model, data, pooler_cache, VectorSearch, k=min(50, len(data.gallery)),
        batch_size=8, mode="composed", index_dtype=torch.float32,
    )
    save_pinpoint_json(args.output_json, out["predictions"])
    metrics = evaluate_predictions(
        out["predictions"], data.queries, ks=(1, 5, 10), subset_predictions=out["subsets"] or None
    )
    print("\n=== Stage 1 Quick Metrics ===")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")
    print(f"  mean_seconds_per_query: {out['timing']['mean_seconds_per_query']:.4f}s")

    # Run PinPoint's official evaluator (Precision@k, Recall@k, mAP@k, NegRecall@k, mAP@k_noNeg)
    pp_dir = Path(args.parquet).resolve().parent
    pp_eval = pp_dir / "evaluate.py"
    if pp_eval.exists():
        import subprocess
        print("\n=== Official PinPoint Metrics ===")
        subprocess.run(
            [
                sys.executable,
                str(pp_eval),
                "--results", str(Path(args.output_json).resolve()),
                "--ground_truth", str(Path(args.parquet).resolve()),
                "--output", str(Path(args.output_csv).resolve()),
            ],
            cwd=str(pp_dir),
            check=False,
        )


if __name__ == "__main__":
    main()
