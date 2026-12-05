"""
make_heldout.py -- choose the identities that are held out from generator training
for the unseen-identity experiment, and write them to <data>/heldout_subjects.txt.

The same file is read by train_translator.py (--subjects seen) and
evaluate.py (--subjects heldout), so every model is tested on the same people.

Usage:  python make_heldout.py --data Data_aligned --n 9 --seed 0
"""
import argparse
import csv
import os
import random

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="Data_aligned")
ap.add_argument("--n", type=int, default=9)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--force", action="store_true", help="overwrite an existing selection")
args = ap.parse_args()

out = os.path.join(args.data, "heldout_subjects.txt")
if os.path.exists(out) and not args.force:
    raise SystemExit(f"{out} already exists (use --force to replace it -- this changes the experiment!)")
with open(os.path.join(args.data, "pairs.csv")) as f:
    subjects = sorted({r["subject"] for r in csv.DictReader(f)}, key=lambda s: int(s.split("_")[0]))
held = sorted(random.Random(args.seed).sample(subjects, args.n), key=lambda s: int(s.split("_")[0]))
with open(out, "w") as f:
    f.write("\n".join(held) + "\n")
print(f"{len(subjects)} identities; held out {len(held)}: {', '.join(held)}")
print(f"generators trained with --subjects seen use the other {len(subjects) - len(held)}")
