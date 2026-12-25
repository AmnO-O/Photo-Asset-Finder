"""Build gallery/sketch.npz, the numbers that src/sketch.py needs. Run from the repository root:

    python hf-space/build_sketch.py --checkpoint path/to/retriever.pt

It downloads a few drawings per word from Google's Quick, Draw! dataset (CC BY 4.0),
encodes them with the fine-tuned model and stores the average drawing, the average
caption and one vector per word for "Looks like". No drawing is stored.
"""
import argparse
import concurrent.futures
import json
import random
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from build_index import load_models, resolve_devices  # noqa: E402
from src.sketch import crop_to_ink, unit  # noqa: E402

SOURCE = "https://storage.googleapis.com/quickdraw_dataset/full/simplified/"
CAPTIONS = ("a sketch of a {}", "a drawing of a {}", "a photo of a {}")

# Things that people draw and that the gallery may hold, as Quick, Draw! names them.
SAME_NAME = """airplane, apple, backpack, banana, basket, basketball, bathtub, beach, bear, bed, belt, bench,
bicycle, bird, book, bread, bridge, bus, butterfly, cactus, cake, camera, campfire, candle, car, castle, cat,
chair, chandelier, church, clock, cloud, cookie, cow, crown, cup, diamond, dog, dolphin, donut, door, dresser,
drums, duck, ear, elephant, eye, eyeglasses, face, fence, fireplace, fish, flamingo, flower, frog, garden,
giraffe, grapes, guitar, hamburger, hand, hat, headphones, helicopter, horse, hot air balloon, house, ice cream,
jacket, key, knife, ladder, lantern, laptop, leaf, light bulb, lighthouse, lion, lipstick, mermaid, microphone,
monkey, moon, mountain, mug, mushroom, necklace, octopus, owl, palm tree, panda, pants, parrot, pear, pencil,
penguin, piano, pig, pillow, pineapple, pizza, rabbit, rainbow, river, sailboat, sandwich, scissors, shark, sheep,
shoe, shorts, sink, skateboard, skull, skyscraper, smiley face, snail, snake, snowflake, snowman, sock, spider,
spoon, squirrel, stairs, star, strawberry, sun, sweater, sword, swan, table, teapot, tent, tiger, toilet, train,
tree, truck, t-shirt, umbrella, vase, violin, watermelon, whale, wine glass, zebra"""
OTHER_NAME = {
    "couch": "sofa",
    "floor lamp": "lamp",
    "house plant": "potted plant",
    "motorbike": "motorcycle",
    "pool": "swimming pool",
    "purse": "handbag",
    "sea turtle": "turtle",
    "teddy-bear": "teddy bear",
    "telephone": "phone",
    "television": "television",
    "wine bottle": "bottle",
    "wristwatch": "watch",
}
# Subjects of the gallery that Quick, Draw! does not have.
WORDS_ONLY = ["dress", "skirt", "boot", "high heel", "ring", "person", "heart", "mirror", "curtain"]
# Quick, Draw! category -> word
WORD_OF = {**{name.strip(): name.strip() for name in SAME_NAME.replace("\n", " ").split(",")}, **OTHER_NAME}


def fetch_drawings(category: str, count: int) -> list:
    """The first recognised drawings of a category. Each one is a list of strokes [xs, ys]."""
    request = urllib.request.Request(
        SOURCE + urllib.parse.quote(category) + ".ndjson", headers={"Range": f"bytes=0-{count * 8000}"}
    )
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                lines = response.read().decode("utf-8", "ignore").split("\n")[:-1]  # the last line is cut off
            break
        except OSError:  # the server drops a connection now and then
            if attempt == 3:
                raise
            time.sleep(1 + attempt)
    drawings = [item["drawing"] for item in map(json.loads, lines) if item["recognized"]]
    return drawings[:count]


def render(strokes, rng: random.Random, size: int = 512) -> Image.Image:
    """Draw strokes like the canvas of the web app does: round dark lines on white paper."""
    image = Image.new("RGB", (size, size), "white")
    draw = ImageDraw.Draw(image)
    scale = size * 0.8 / 255  # Quick, Draw! coordinates go from 0 to 255
    width = rng.choice([4, 6, 8, 11, 14])
    for xs, ys in (stroke[:2] for stroke in strokes):
        points = [(x * scale + size * 0.1, y * scale + size * 0.1) for x, y in zip(xs, ys)]
        if len(points) > 1:
            draw.line(points, fill="#1F1F24", width=width, joint="curve")
        for x, y in points:
            draw.ellipse((x - width / 2, y - width / 2, x + width / 2, y + width / 2), fill="#1F1F24")
    return crop_to_ink(image)


def encode_images(model, images: list, batch_size: int) -> np.ndarray:
    vectors = []
    for start in range(0, len(images), batch_size):
        batch = images[start : start + batch_size]
        pixels = model.processor(images=batch, return_tensors="pt")["pixel_values"].to(model.device)
        vectors.append(unit(model.backbone.get_image_features(pixel_values=pixels).float().cpu().numpy()))
        print(f"  encoded {start + len(batch)}/{len(images)}", flush=True)
    return np.concatenate(vectors)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, help="Path to retriever.pt")
    parser.add_argument("--per-word", type=int, default=4, help="Drawings per word (default 4)")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--out", default=str(ROOT / "gallery" / "sketch.npz"))
    args = parser.parse_args()

    words = sorted({*WORD_OF.values(), *WORDS_ONLY})
    categories = sorted(WORD_OF)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        found = list(executor.map(lambda name: fetch_drawings(name, args.per_word), categories))
    rng = random.Random(42)
    images = [render(strokes, rng) for drawings in found for strokes in drawings]
    print(f"{len(images)} drawings of {len(categories)} subjects, {len(words)} words", flush=True)

    # Many CPUs are very slow with the half precision that the checkpoint uses.
    model = load_models(Path(args.checkpoint), resolve_devices(args.device, 1))[0].float()
    with torch.inference_mode():
        vectors = encode_images(model, images, args.batch_size)
        captions = np.stack(
            [
                model.encode_query(None, model.tokens([caption.format(word) for word in words]), mode="text").float().cpu().numpy()
                for caption in CAPTIONS
            ]
        )
    np.savez_compressed(
        args.out,
        style=vectors.mean(axis=0).astype(np.float32),
        text_mean=captions[-1].mean(axis=0).astype(np.float32),  # searches start with "a photo of"
        words=np.array(words),
        word_vectors=unit(sum(unit(group - group.mean(axis=0)) for group in captions)).astype(np.float32),
    )
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
