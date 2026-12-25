"""Sketch search of the Hugging Face Space (hf-space/src/sketch.py). No model needed."""
import importlib.util
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

SPACE = Path(__file__).resolve().parent.parent / "hf-space"
spec = importlib.util.spec_from_file_location("paf_sketch", SPACE / "src" / "sketch.py")
sketch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sketch)


def one_hot(*axes):
    vector = np.zeros(8, dtype=np.float32)
    vector[list(axes)] = 1
    return sketch.unit(vector)


def make_search(tmp_path):
    """Axis 0 means "is a line drawing", axes 1-3 are subjects, axis 4 means "is a photo"."""
    path = tmp_path / "sketch.npz"
    np.savez(
        path,
        style=one_hot(0),
        text_mean=one_hot(5),
        words=np.array(["dog", "house", "car"]),
        word_vectors=np.stack([one_hot(1), one_hot(2), one_hot(3)]),
    )
    gallery = np.stack([one_hot(0, 7), one_hot(4, 1), one_hot(4, 2), one_hot(4, 3)])
    return sketch.SketchSearch(path, gallery), gallery


def test_a_drawing_finds_the_photo_and_not_other_drawings(tmp_path):
    search, gallery = make_search(tmp_path)
    house = sketch.unit(3 * one_hot(0) + one_hot(2))
    assert int(np.argmax(gallery @ house)) == 0  # a plain search returns the doodle
    _, rows = search.rank(search.query(house[None], [True], None), 2)
    assert rows[0] == 2
    assert search.guess(house)[0] == "house"


def test_words_and_a_second_photo_change_the_query(tmp_path):
    search, gallery = make_search(tmp_path)
    house = sketch.unit(3 * one_hot(0) + one_hot(2))
    car_text = sketch.unit(3 * one_hot(5) + one_hot(3))
    _, rows = search.rank(search.query(house[None], [True], car_text), 2)
    assert set(rows) == {2, 3}
    _, rows = search.rank(search.query(np.stack([house, gallery[1]]), [True, False], None), 2)
    assert set(rows) == {1, 2}


def test_crop_to_ink_centres_a_small_drawing_from_the_corner():
    page = Image.new("RGB", (1200, 900), "white")
    ImageDraw.Draw(page).rectangle((1100, 20, 1180, 60), outline="black", width=4)
    cropped = sketch.crop_to_ink(page)
    assert cropped.width == cropped.height < 120
    ink = np.argwhere(np.asarray(cropped.convert("L")) < 128)
    assert np.allclose((ink.min(axis=0) + ink.max(axis=0)) / 2, cropped.width / 2, atol=1.5)
    blank = Image.new("RGB", (40, 30), "white")
    assert sketch.crop_to_ink(blank).size == (40, 30)
