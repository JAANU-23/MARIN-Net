"""
Helper script to extract & pair downloaded SAR input images (e.g. images.zip)
with the already-extracted ground-truth masks in datasets/{train,test}/{palsar,sentinel}/gt/.

Usage:
  python prepare_images.py --zip C:\\Users\\Ananya\\Downloads\\images.zip
  python prepare_images.py --dir C:\\Users\\Ananya\\Downloads\\images
"""

import argparse
import shutil
import zipfile
from pathlib import Path

from data import discover_pairs, infer_oil_pixel_polarity


def classify_image(path_str: str):
    norm = path_str.replace("\\", "/")
    parts = [p.lower() for p in norm.split("/")]
    fname = Path(norm).name
    lower_name = fname.lower()

    if fname.startswith(".") or "__macosx" in parts or ".ds_store" in lower_name:
        return None
    if Path(fname).suffix.lower() not in (".jpg", ".jpeg", ".png", ".tif", ".tiff"):
        return None

    # Detect split
    if "val" in parts or "test" in parts:
        dst_split = "test"
    elif "train" in parts:
        dst_split = "train"
    else:
        return None

    # Detect sensor
    if "palsar" in lower_name or "palsar" in parts:
        sensor = "palsar"
    elif "sentinel" in lower_name or "sentinel" in parts:
        sensor = "sentinel"
    else:
        return None

    return dst_split, sensor, fname


def main():
    p = argparse.ArgumentParser(description="Extract/copy SAR images into datasets/{train,test}/{palsar,sentinel}/sat/")
    src_group = p.add_mutually_exclusive_group(required=True)
    src_group.add_argument("--zip", type=str, help="Path to images.zip")
    src_group.add_argument("--dir", type=str, help="Path to extracted images folder")
    p.add_argument("--out_base", type=str, default="datasets")
    args = p.parse_args()

    base = Path(args.out_base)
    counts = {}

    if args.zip:
        with zipfile.ZipFile(args.zip, "r") as z:
            for info in z.infolist():
                if info.is_dir():
                    continue
                hit = classify_image(info.filename)
                if hit is None:
                    continue
                dst_split, sensor, fname = hit
                dst = base / dst_split / sensor / "sat" / fname
                dst.parent.mkdir(parents=True, exist_ok=True)
                with z.open(info) as src_f, open(dst, "wb") as dst_f:
                    shutil.copyfileobj(src_f, dst_f)
                key = f"{dst_split}/{sensor}/sat"
                counts[key] = counts.get(key, 0) + 1
    else:
        src_root = Path(args.dir)
        for fpath in src_root.rglob("*"):
            if not fpath.is_file():
                continue
            rel = str(fpath.relative_to(src_root))
            hit = classify_image(rel)
            if hit is None:
                continue
            dst_split, sensor, fname = hit
            dst = base / dst_split / sensor / "sat" / fname
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(fpath, dst)
            key = f"{dst_split}/{sensor}/sat"
            counts[key] = counts.get(key, 0) + 1

    print("\n--- Extracted SAR Images ---")
    for k in sorted(counts):
        print(f"  {k}: {counts[k]}")

    print("\n--- Verifying Paired (Image, Mask) Splits ---")
    for split in ("train", "test"):
        for sensor in ("palsar", "sentinel"):
            folder = base / split / sensor
            try:
                pairs = discover_pairs(str(folder))
                pol = infer_oil_pixel_polarity(pairs)
                print(
                    f"  [OK] {split}/{sensor}: {len(pairs)} matched pairs | "
                    f"suggested oil_pixel_value={pol['suggested_oil_pixel_value']} "
                    f"(frac>=128: {pol['fraction_ge_128']:.3f})"
                )
            except Exception as e:
                print(f"  [MISSING] {split}/{sensor}: {e}")


if __name__ == "__main__":
    main()
