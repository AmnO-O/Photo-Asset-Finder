"""Sketch search on top of the photo model.

The model places every line drawing in one corner of its embedding space, so a plain
search with a drawing returns other drawings. Subtracting the average drawing leaves
the subject. Photos and text are centred the same way, so all three can be compared.

gallery/sketch.npz holds the averages and the words for "Looks like" (see build_sketch.py).
"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops

# Strength of the words against the pictures. More makes words clearer, less keeps closer to the drawing.
TEXT_WEIGHT = 1.5
GUESS_COUNT = 5
INK_THRESHOLD = 24
CROP_MARGIN = 0.12


def unit(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)


def crop_to_ink(image: Image.Image) -> Image.Image:
    """Cut a drawing on white paper to a square around its lines.

    The processor crops wide images to the middle, which would cut a drawing near the edge.
    """
    image = image.convert("RGB")
    white = Image.new("RGB", image.size, "white")
    ink = ImageChops.difference(image, white).convert("L").point(lambda value: 255 if value > INK_THRESHOLD else 0)
    box = ink.getbbox()
    if box is None:
        return image
    left, top, right, bottom = box
    side = max(right - left, bottom - top, 1)
    side += 2 * round(side * CROP_MARGIN)
    square = Image.new("RGB", (side, side), "white")
    square.paste(image.crop(box), ((side - (right - left)) // 2, (side - (bottom - top)) // 2))
    return square


class SketchSearch:
    def __init__(self, path: Path, gallery: np.ndarray):
        with np.load(path) as data:
            self.style = data["style"].astype(np.float32)
            self.text_mean = data["text_mean"].astype(np.float32)
            self.words = [str(word) for word in data["words"]]
            self.word_vectors = data["word_vectors"].astype(np.float32)
        self.photo_mean = gallery.mean(axis=0)
        self.gallery = unit(gallery - self.photo_mean)

    def query(self, images: np.ndarray, is_sketch: list[bool], text: np.ndarray | None) -> np.ndarray:
        """Join unit image vectors and an optional unit text vector into one centred query."""
        means = np.stack([self.style if drawn else self.photo_mean for drawn in is_sketch])
        query = unit(unit(images - means).mean(axis=0))
        if text is not None:
            query = unit(query + TEXT_WEIGHT * unit(text - self.text_mean))
        return query

    def rank(self, query: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray]:
        scores = self.gallery @ query
        rows = np.argsort(-scores)[:count]
        return scores[rows], rows

    def guess(self, sketch: np.ndarray) -> list[str]:
        scores = self.word_vectors @ unit(sketch - self.style)
        return [self.words[row] for row in np.argsort(-scores)[:GUESS_COUNT]]
