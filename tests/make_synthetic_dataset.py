"""Build a tiny synthetic dataset in the MVTec AD folder layout (offline smoke tests).

    python tests/make_synthetic_dataset.py OUT_ROOT [--category bottle]

Creates OUT_ROOT/<category>/{train/good, test/good, test/scratch, ground_truth/scratch}
with 128x128 images of a gray disk; "scratch" images get a dark line + a binary mask.
This is only to exercise the code path train -> eval -> export -> Inspector on CPU.
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

SIZE = 128


def disk(rng):
    img = Image.new("RGB", (SIZE, SIZE), (30, 30, 30))
    d = ImageDraw.Draw(img)
    r = 44 + rng.integers(-2, 3)
    cx, cy = SIZE // 2 + rng.integers(-2, 3), SIZE // 2 + rng.integers(-2, 3)
    g = int(150 + rng.integers(-8, 9))
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(g, g, g))
    arr = np.asarray(img).astype(np.int16) + rng.integers(-6, 7, (SIZE, SIZE, 3))
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def scratch(img, rng):
    mask = Image.new("L", (SIZE, SIZE), 0)
    x0, y0 = rng.integers(35, 60), rng.integers(35, 60)
    x1, y1 = x0 + rng.integers(20, 35), y0 + rng.integers(15, 35)
    ImageDraw.Draw(img).line([x0, y0, x1, y1], fill=(10, 10, 10), width=4)
    ImageDraw.Draw(mask).line([x0, y0, x1, y1], fill=255, width=4)
    return img, mask


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out_root")
    p.add_argument("--category", default="bottle")
    p.add_argument("--n-train", type=int, default=20)
    p.add_argument("--n-test-good", type=int, default=8)
    p.add_argument("--n-defect", type=int, default=6)
    a = p.parse_args()
    rng = np.random.default_rng(0)
    base = Path(a.out_root) / a.category
    dirs = {k: base / k for k in ["train/good", "test/good", "test/scratch", "ground_truth/scratch"]}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    for i in range(a.n_train):
        disk(rng).save(dirs["train/good"] / f"{i:03d}.png")
    for i in range(a.n_test_good):
        disk(rng).save(dirs["test/good"] / f"{i:03d}.png")
    for i in range(a.n_defect):
        img, mask = scratch(disk(rng), rng)
        img.save(dirs["test/scratch"] / f"{i:03d}.png")
        mask.save(dirs["ground_truth/scratch"] / f"{i:03d}_mask.png")
    print(f"Synthetic dataset written to {base}")


if __name__ == "__main__":
    main()
