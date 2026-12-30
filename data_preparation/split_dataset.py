#!/usr/bin/env python3
"""
Build a leakage-controlled train/val/test dataset (70/15/15) from:
  - originals  : Originals/<class>/            (files with no "_" in the name)
  - augmented  : Augmented/<class>/            (files like 20u165_sharpen_.jpg)

Rules
  1. Split the ORIGINALS per class (stratified) 70 / 15 / 15 with a fixed seed.
  2. train = its originals + ALL augmented copies derived from those originals.
  3. val / test = originals only (no augmented images).

An augmented file "20u165_sharpen_.jpg" belongs to original "20u165"
(the part of the name before the first underscore).

Output layout
    <out>/train/<class>/...
    <out>/val/<class>/...
    <out>/test/<class>/...

Usage
    python split_dataset.py --originals Originals --augmented Augmented --out Dataset --dry-run
    python split_dataset.py --originals Originals --augmented Augmented --out Dataset
"""
import argparse
import csv
import random
import shutil
from collections import defaultdict
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def is_image(p: Path) -> bool:
    return p.is_file() and p.suffix.lower() in IMAGE_EXTS


def base_name(p: Path) -> str:
    """'20u165_sharpen_.jpg' -> '20u165' ; '20u72.jpg' -> '20u72'"""
    return p.stem.split("_")[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--originals", type=Path, required=True, help="Folder with <class>/ subfolders of originals")
    ap.add_argument("--augmented", type=Path, required=True,
                    help="Folder with <class>/ subfolders holding the augmented images")
    ap.add_argument("--out", type=Path, required=True, help="Output folder for train/val/test")
    ap.add_argument("--train", type=float, default=0.70)
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--move", action="store_true", help="Move instead of copy (copy is the safe default)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    for d in (args.originals, args.augmented):
        if not d.is_dir():
            raise SystemExit(f"Not a directory: {d}")
    if args.out.exists() and any(args.out.iterdir()) and not args.dry_run:
        raise SystemExit(f"Output folder is not empty: {args.out} (choose a new one to avoid mixing splits)")

    op = shutil.move if args.move else shutil.copy2
    rng = random.Random(args.seed)
    manifest = []  # (split, class, kind, filename)
    summary = []

    def place(src: Path, split: str, cls: str, kind: str):
        dst = args.out / split / cls / src.name
        manifest.append((split, cls, kind, src.name))
        if not args.dry_run:
            dst.parent.mkdir(parents=True, exist_ok=True)
            op(str(src), str(dst))

    for cls_dir in sorted(p for p in args.originals.iterdir() if p.is_dir()):
        cls = cls_dir.name
        originals = sorted(f for f in cls_dir.iterdir() if is_image(f))
        if not originals:
            continue

        # ---- split originals (stratified per class) ----
        rng.shuffle(originals)
        n = len(originals)
        n_train = round(n * args.train)
        n_val = round(n * args.val)
        splits = {
            "train": originals[:n_train],
            "val": originals[n_train:n_train + n_val],
            "test": originals[n_train + n_val:],
        }
        split_of = {base_name(f): s for s, files in splits.items() for f in files}

        # ---- index augmented images from the previous directory ----
        aug_dir = args.augmented / cls
        augmented = []
        if aug_dir.is_dir():
            augmented = [f for f in aug_dir.iterdir() if is_image(f) and "_" in f.stem]
        else:
            print(f"  warning: no augmented folder for class '{cls}' at {aug_dir}")

        for s, files in splits.items():
            for f in files:
                place(f, s, cls, "original")

        n_aug_train = n_orphan = n_dropped = 0
        for a in sorted(augmented):
            s = split_of.get(base_name(a))
            if s is None:
                n_orphan += 1          # augmented image whose original isn't in Originals/
            elif s == "train":
                place(a, "train", cls, "augmented")
                n_aug_train += 1
            else:
                n_dropped += 1         # augmented copy of a val/test original -> excluded

        summary.append((cls, n, len(splits["train"]), len(splits["val"]), len(splits["test"]),
                        n_aug_train, n_dropped, n_orphan))

    # ---- report ----
    print(f"\n{'class':<8}{'orig':>6}{'train':>7}{'val':>6}{'test':>6}{'aug->train':>12}{'aug excl.':>11}{'orphans':>9}")
    for row in summary:
        print(f"{row[0]:<8}{row[1]:>6}{row[2]:>7}{row[3]:>6}{row[4]:>6}{row[5]:>12}{row[6]:>11}{row[7]:>9}")
    print("\naug excl. = augmented copies of val/test originals (deliberately left out)")
    print("orphans   = augmented files with no matching original in Originals/ (not placed)")

    if args.dry_run:
        print("\nDry run: nothing was copied or moved.")
        return

    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "split_manifest.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["split", "class", "kind", "filename"])
        w.writerows(manifest)
    print(f"\nDone. {'Moved' if args.move else 'Copied'} {len(manifest)} files to {args.out}")
    print(f"Manifest written to {args.out / 'split_manifest.csv'}")


if __name__ == "__main__":
    main()
