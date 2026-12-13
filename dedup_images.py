"""
dedup_images.py
================
Reviewer-requested fix: duplicate source images must be REMOVED before the
train/test split is made -- not just mentioned as a limitation.

WHAT THIS DOES
---------------
1. Recursively scans one or more root folders (your chest/brain CT source
   folders -- the same folders you pass as `--data` to train_detection.py).
2. Computes an exact MD5 hash of every image file's bytes.
3. Groups files with identical hashes (true, byte-for-byte duplicates --
   e.g. the same slice exported twice, or copied into two class folders).
4. Keeps exactly ONE file per duplicate group (the one with the
   alphabetically-first path, so the choice is deterministic and repeatable)
   and copies only the survivors into a new, clean output folder.
5. Writes a CSV report (`dedup_report.csv`) listing every duplicate group
   found, so you can show reviewers exactly what was removed and why.

HOW TO RUN  (from inside Hybrid_Quantum_CT_Project, in VS Code's terminal)
----------------------------------------------------------------------------
    py dedup_images.py --data "path\to\chest_ct_source" "path\to\brain_ct_source" --out clean_data

That creates:
    clean_data\chest_ct_source\...   (deduplicated copy)
    clean_data\brain_ct_source\...   (deduplicated copy)
    dedup_report.csv

Then, for EVERY training/evaluation command from now on, point --data at the
clean_data folders instead of the originals, e.g.:
    py train_detection.py --model classical --data clean_data\chest_ct_source clean_data\brain_ct_source --seed 1

IMPORTANT: run this ONCE, before you start the 5-seed training runs. Do not
re-run it between seeds -- every seed must train/test on the exact same
(deduplicated) image pool, so the only thing that differs between seeds is
the model's random initialization and the random tampering draws, not the
underlying image pool.
"""

import argparse
import csv
import hashlib
import os
import shutil
from collections import defaultdict

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def _hash_file(path: str, chunk_size: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _scan_images(root: str):
    paths = []
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            if fn.lower().endswith(IMAGE_EXTENSIONS):
                paths.append(os.path.join(dirpath, fn))
    return sorted(paths)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", nargs="+", required=True,
                         help="One or more root folders to scan and deduplicate.")
    parser.add_argument("--out", type=str, default="clean_data",
                         help="Output folder for the deduplicated copies.")
    parser.add_argument("--report", type=str, default="dedup_report.csv")
    parser.add_argument("--dry_run", action="store_true",
                         help="Only print/report what would be removed; don't copy any files.")
    args = parser.parse_args()

    hash_to_paths = defaultdict(list)
    all_paths = []

    for root in args.data:
        root = os.path.normpath(root)
        found = _scan_images(root)
        if not found:
            print(f"[warn] no images found under {root}")
        print(f"[info] scanning {len(found)} images under {root} ...")
        for p in found:
            all_paths.append((root, p))
            hash_to_paths[_hash_file(p)].append(p)

    total_files = len(all_paths)
    duplicate_groups = {h: ps for h, ps in hash_to_paths.items() if len(ps) > 1}
    n_duplicate_files = sum(len(ps) - 1 for ps in duplicate_groups.values())  # extras, not counting the survivor

    print(f"\n[result] total images scanned : {total_files}")
    print(f"[result] duplicate groups found: {len(duplicate_groups)}")
    print(f"[result] duplicate files to remove (keeping 1 per group): {n_duplicate_files}")
    print(f"[result] images remaining after dedup: {total_files - n_duplicate_files}")

    # Decide, for every original path, whether it survives.
    survivors = set()
    removed = set()
    for h, ps in hash_to_paths.items():
        ps_sorted = sorted(ps)
        survivors.add(ps_sorted[0])
        for extra in ps_sorted[1:]:
            removed.add(extra)

    # Write the CSV report (every duplicate group, which file was kept, which were dropped).
    with open(args.report, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["md5_hash", "kept_path", "removed_path"])
        for h, ps in sorted(duplicate_groups.items()):
            ps_sorted = sorted(ps)
            kept = ps_sorted[0]
            for extra in ps_sorted[1:]:
                writer.writerow([h, kept, extra])
    print(f"[info] wrote duplicate report -> {args.report}")

    if args.dry_run:
        print("[info] --dry_run set: no files were copied.")
        return

    # Copy survivors into the clean output tree, preserving each root's folder name
    # so the internal layout (class subfolders etc.) is unchanged.
    n_copied = 0
    for root, p in all_paths:
        if p not in survivors:
            continue
        root_name = os.path.basename(os.path.normpath(root))
        rel = os.path.relpath(p, root)
        dest = os.path.join(args.out, root_name, rel)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        shutil.copy2(p, dest)
        n_copied += 1

    print(f"[done] copied {n_copied} deduplicated images into '{args.out}/'")
    print(f"[done] point --data at the subfolders of '{args.out}/' for every training/eval run from now on.")


if __name__ == "__main__":
    main()
