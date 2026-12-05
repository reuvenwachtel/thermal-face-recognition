"""
thesis_data.py -- dataset for the registered IRIS pairs produced by prep_align.py
"""
import csv
import os
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


HELDOUT_FILE = "heldout_subjects.txt"


def heldout_subjects(data_root):
    """Identities listed in <data_root>/heldout_subjects.txt (empty set if the file does not exist)."""
    p = os.path.join(data_root, HELDOUT_FILE)
    if not os.path.exists(p):
        return set()
    with open(p) as f:
        return {line.strip() for line in f if line.strip()}


def load_pairs(data_root, splits=("train",), include_flagged=True, folders=None, subjects="all"):
    """subjects: 'all' | 'seen' (exclude held-out identities) | 'heldout' (only held-out identities).
    With 'heldout', labels are re-numbered 0..K-1 over the held-out identities."""
    with open(os.path.join(data_root, "pairs.csv")) as f:
        rows = list(csv.DictReader(f))
    held = heldout_subjects(data_root)
    if subjects != "all" and not held:
        raise FileNotFoundError(f"{data_root}/{HELDOUT_FILE} missing -- run make_heldout.py first")
    out = []
    for r in rows:
        if r["split"] not in splits:
            continue
        if not include_flagged and int(float(r.get("flagged") or 0)):
            continue
        if folders is not None and r["folder"].lower() not in folders:
            continue
        if subjects == "seen" and r["subject"] in held:
            continue
        if subjects == "heldout" and r["subject"] not in held:
            continue
        r["label"] = int(r["label"])
        out.append(r)
    if subjects == "heldout":
        remap = {l: i for i, l in enumerate(sorted({r["label"] for r in out}))}
        for r in out:
            r["label"] = remap[r["label"]]
    return out


def num_classes(data_root, rows=None):
    """Number of identity labels in `rows`, or in the whole pairs.csv if rows is None."""
    if rows is not None:
        return 1 + max(r["label"] for r in rows)
    with open(os.path.join(data_root, "pairs.csv")) as f:
        return 1 + max(int(r["label"]) for r in csv.DictReader(f))


class PairDataset(Dataset):
    """Returns (ir[1,H,W], vis[3,H,W] RGB, label, index); images scaled to [-1, 1].
    With augment=True the SAME random flip / rotation / scale is applied to both images."""

    def __init__(self, data_root, rows, augment=False, max_rot=10.0, scale=(0.95, 1.05)):
        self.root, self.rows, self.augment = data_root, rows, augment
        self.max_rot, self.scale = max_rot, scale

    def __len__(self):
        return len(self.rows)

    def _paired_aug(self, ir, vis):
        if random.random() < 0.5:
            ir, vis = ir[:, ::-1], vis[:, ::-1]
        h, w = ir.shape[:2]
        M = cv2.getRotationMatrix2D((w / 2, h / 2), random.uniform(-self.max_rot, self.max_rot),
                                    random.uniform(*self.scale))
        ir = cv2.warpAffine(np.ascontiguousarray(ir), M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        vis = cv2.warpAffine(np.ascontiguousarray(vis), M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        return ir, vis

    def __getitem__(self, i):
        r = self.rows[i]
        ir = cv2.imread(os.path.join(self.root, r["ir_path"]), cv2.IMREAD_GRAYSCALE)
        vis = cv2.cvtColor(cv2.imread(os.path.join(self.root, r["vis_path"]), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        if self.augment:
            ir, vis = self._paired_aug(ir, vis)
        ir = torch.from_numpy(np.ascontiguousarray(ir)).float()[None] / 127.5 - 1
        vis = torch.from_numpy(np.ascontiguousarray(vis)).float().permute(2, 0, 1) / 127.5 - 1
        return ir, vis, r["label"], i
