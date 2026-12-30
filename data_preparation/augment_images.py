#!/usr/bin/env python3
"""
Create the 224 x 224 originals and the offline augmented copies used in the study.

Ten deterministic OpenCV transforms are applied to every full-size source image, and each
result is then resized to 224 x 224 pixels. The order matters: kernel sizes such as 300 or
the 11-pixel threshold window refer to full-size pixels, so resizing first gives clearly
different images. The number of parameter settings per transform depends on the class, which gives the multipliers
reported in the paper: 10 copies per original for 20u, Tinko and Dida, 17 for Coil and
25 for Tita.

Input     <source>/<class>/<name>.jpg          full-size images, no underscore in <name>
Outputs   <originals>/<class>/<name>.jpg       resized originals
          <augmented>/<class>/<name>_<transform>_<parameter>.jpg

Copies are made for every image. split_dataset.py then keeps only the copies of training
originals and leaves out the copies of validation and test originals.

The part of the file name before the first underscore identifies the original. The split
script uses it to keep an original and its copies together, so do not rename the files.
Some transform labels are misspelt ("addeptive", "gausian"); they are kept because the
study's files carry these names.

Note on "hue" and "saturation": these two labels are also kept from the study's files, but
both transforms act on the V (brightness) channel of HSV, not on H or S.
    saturation_<k>  brightens: V + k, clipped at 255
    hue_<k>         darkens:   V - k in 8-bit arithmetic, so pixels with V < k wrap around
                    to bright values (V - k + 256)

The transforms are adapted from the Aisangam tutorial "Image Augmentation Using OpenCV and
Python" (http://www.aisangam.com/).

Usage
    python augment_images.py --source FullSize --originals Originals --augmented Augmented
"""
import argparse
import io
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

SIZE = (224, 224)
SHARPEN_KERNEL = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
EMBOSS_KERNEL = np.array([[0, -1, -1], [1, 0, -1], [1, 1, 0]])


def invert(img, level):
    """level - pixel, in 8-bit arithmetic (wraps around when pixel > level)."""
    return (level - img.astype(np.int16)).astype(np.uint8)


def _shift_value(img, fn):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hsv[:, :, 2] = fn(hsv[:, :, 2].astype(np.int16)).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def hue(img, k):
    return _shift_value(img, lambda v: v - k)


def saturation(img, k):
    return _shift_value(img, lambda v: np.minimum(v + k, 255))


def gaussian_blur(img, sigma):
    return cv2.GaussianBlur(img, (5, 5), sigma)


def _morphology(op):
    return lambda img, size: cv2.morphologyEx(img, op, np.ones((size, size), np.uint8))


def sharpen(img, _):
    return cv2.filter2D(img, -1, SHARPEN_KERNEL)


def emboss(img, _):
    return (cv2.filter2D(img, -1, EMBOSS_KERNEL).astype(np.int16) + 128).astype(np.uint8)


def adaptive_threshold(img, _):
    """Adaptive Gaussian threshold on each colour channel separately."""
    return cv2.merge([cv2.adaptiveThreshold(ch, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                            cv2.THRESH_BINARY_INV, 11, 2) for ch in cv2.split(img)])


TRANSFORMS = {
    "addeptive_gaussian": adaptive_threshold,
    "emboss": emboss,
    "sharpen": sharpen,
    "black_hat": _morphology(cv2.MORPH_BLACKHAT),
    "top_hat": _morphology(cv2.MORPH_TOPHAT),
    "morph_grad": _morphology(cv2.MORPH_GRADIENT),
    "inverted": invert,
    "saturation": saturation,
    "hue": hue,
    "gausian_blur": gaussian_blur,
}

# Parameter settings per class. "" marks a transform that has no parameter.
_FIXED = {"addeptive_gaussian": [""], "emboss": [""], "sharpen": [""]}
SETTINGS_10 = {**_FIXED, "black_hat": [300], "top_hat": [300], "morph_grad": [10], "inverted": [200],
               "saturation": [100], "hue": [100], "gausian_blur": [0.75]}
SETTINGS_17 = {**_FIXED, "black_hat": [200, 300], "top_hat": [200, 300], "morph_grad": [5, 10],
               "inverted": [200, 255], "saturation": [50, 100], "hue": [50, 100], "gausian_blur": [0.25, 0.75]}
SETTINGS_25 = {**_FIXED, "black_hat": [200, 300, 500], "top_hat": [200, 300, 500], "morph_grad": [5, 10, 15],
               "inverted": [100, 200, 255], "saturation": [50, 100, 150], "hue": [50, 100, 150],
               "gausian_blur": [0.25, 0.75, 1.25, 1.75]}
CLASS_SETTINGS = {"20u": SETTINGS_10, "Tinko": SETTINGS_10, "Dida": SETTINGS_10,
                  "Coil": SETTINGS_17, "Tita": SETTINGS_25}


def augment(img, settings):
    """Yield (file name suffix, augmented image) for every transform setting."""
    for name, params in settings.items():
        for p in params:
            yield f"{name}_{p}", TRANSFORMS[name](img, p)


def save_resized(im, path):
    """Resize without keeping the aspect ratio and save with Pillow's default JPEG quality."""
    im.convert("RGB").resize(SIZE, Image.BICUBIC).save(path, "JPEG")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", type=Path, required=True, help="Folder with <class>/ subfolders of full-size images")
    ap.add_argument("--originals", type=Path, required=True, help="Output folder for the resized originals")
    ap.add_argument("--augmented", type=Path, required=True, help="Output folder for the augmented copies")
    args = ap.parse_args()

    if not args.source.is_dir():
        raise SystemExit(f"Not a directory: {args.source}")
    if args.source.resolve() in (args.originals.resolve(), args.augmented.resolve()):
        raise SystemExit("The output folders must differ from --source, or the full-size images would be overwritten")

    for cls_dir in sorted(p for p in args.source.iterdir() if p.is_dir()):
        settings = CLASS_SETTINGS.get(cls_dir.name)
        if settings is None:
            print(f"[{cls_dir.name}] skipped: no augmentation settings for this class")
            continue
        orig_dir, aug_dir = args.originals / cls_dir.name, args.augmented / cls_dir.name
        orig_dir.mkdir(parents=True, exist_ok=True)
        aug_dir.mkdir(parents=True, exist_ok=True)
        files = sorted(f for f in cls_dir.glob("*.jpg") if "_" not in f.stem)
        n = 0
        for f in files:
            img = cv2.imread(str(f))
            if img is None:
                raise SystemExit(f"Could not read {f}")
            with Image.open(f) as im:
                save_resized(im, orig_dir / f.name)
            for suffix, aug in augment(img, settings):
                jpeg = cv2.imencode(".jpg", aug)[1].tobytes()      # the study saved a full-size JPEG first
                with Image.open(io.BytesIO(jpeg)) as im:
                    save_resized(im, aug_dir / f"{f.stem}_{suffix}.jpg")
                n += 1
        print(f"[{cls_dir.name}] {len(files)} originals, {n} augmented copies")


if __name__ == "__main__":
    main()
