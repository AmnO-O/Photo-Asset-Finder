"""Measure the sketch search with drawings that build_sketch.py did not use. Run from the repository root:

    python hf-space/eval_sketch.py --checkpoint path/to/retriever.pt

The gallery has no labels, so a result counts as a hit when it is also among the 20 best
photos of the word search "a photo of a <subject>". This compares settings; it is not an
absolute accuracy, and it favours searches that contain the word.
"""
import argparse
import concurrent.futures
import random
import sys
from pathlib import Path

import faiss
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from build_index import load_models, resolve_devices  # noqa: E402
from build_sketch import WORD_OF, encode_images, fetch_drawings, render  # noqa: E402
from src.sketch import SketchSearch  # noqa: E402

TOP_K = 10
RELEVANT = 20


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, help="Path to retriever.pt")
    parser.add_argument("--skip", type=int, default=4, help="Drawings per word used by build_sketch.py (default 4)")
    parser.add_argument("--per-word", type=int, default=4, help="Drawings per word to test (default 4)")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()

    index = faiss.read_index(str(ROOT / "gallery" / "index.faiss"))
    gallery = index.reconstruct_n(0, index.ntotal)
    search = SketchSearch(ROOT / "gallery" / "sketch.npz", gallery)

    categories = sorted(WORD_OF)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        found = list(executor.map(lambda name: fetch_drawings(name, args.skip + args.per_word)[args.skip :], categories))
    rng = random.Random(7)
    subjects = [WORD_OF[name] for name, drawings in zip(categories, found) for _ in drawings]
    images = [render(strokes, rng) for drawings in found for strokes in drawings]

    # Many CPUs are very slow with the half precision that the checkpoint uses.
    model = load_models(Path(args.checkpoint), resolve_devices(args.device, 1))[0].float()

    def encode_text(texts):
        return model.encode_query(None, model.tokens(texts), mode="text").float().cpu().numpy()

    with torch.inference_mode():
        sketches = encode_images(model, images, args.batch_size)
        words = sorted(set(subjects))
        relevant = {
            word: set(np.argsort(-(gallery @ vector))[:RELEVANT])
            for word, vector in zip(words, encode_text([f"a photo of a {word}" for word in words]))
        }
        texts = dict(zip(words, encode_text([f"a photo of {word}" for word in words])))

    settings = {
        "drawing, plain model": [np.argsort(-(gallery @ sketch))[:TOP_K] for sketch in sketches],
        "drawing, style removed": [
            search.rank(search.query(sketch[None], [True], None), TOP_K)[1] for sketch in sketches
        ],
        "drawing + right word": [
            search.rank(search.query(sketch[None], [True], texts[word]), TOP_K)[1]
            for sketch, word in zip(sketches, subjects)
        ],
    }
    print(f"\n{len(images)} drawings of {len(categories)} subjects, gallery of {len(gallery)} photos")
    for name, results in settings.items():
        hits = np.mean([len(relevant[word].intersection(rows)) for word, rows in zip(subjects, results)])
        different = len({int(row) for rows in results for row in rows})
        print(f"{name:24} hits in the top {TOP_K}: {hits:.2f}   different photos over all searches: {different}")

    guesses = [search.guess(sketch) for sketch in sketches]
    first = np.mean([guess[0] == word for guess, word in zip(guesses, subjects)])
    listed = np.mean([word in guess for guess, word in zip(guesses, subjects)])
    print(f"Looks like: first word right {first:.0%}, right word among the {len(guesses[0])} shown {listed:.0%}")


if __name__ == "__main__":
    main()
