"""
prep_align.py -- Build a registered, cropped, fixed-split version of the IRIS
thermal/visible face data.

Why: in the raw IRIS frames the LWIR and visible cameras have different fields
of view (the IR image is zoomed ~1.3x and offset). A pixel-wise loss (L1) on
unregistered pairs forces the generator to average over the misalignment,
which produces blur. This script:

  1. Maps every visible frame into the IR frame with a similarity transform
     (scale, x-offset, y-offset). Because the camera rig moved slightly between
     recording sessions, one transform is estimated PER SUBJECT by maximising
     the mean mutual information (MI) over ~24 of that subject's pairs.
  2. Refines each pair with a small shift (+-6 px) that maximises MI.
     Pairs are flagged only when their MI is
     far below the subject's median -- usually the two cameras fired at
     slightly different moments while the head was moving.
  3. Crops a square head region from the IR active area (removes the camera
     on-screen text and colour bar) and saves both images at 256x256.
  4. Assigns a fixed, identity-preserving split for every subject:
        train : Expression/ex1, ex2 and Illumination/2on, Lon, Off
        test  : Expression/ex3 and Illumination/Ron   (unseen sequences)
        dark  : Illumination/Dark (IR only is meaningful; used as an extra
                recognition test -- visible camera sees almost nothing)
     Subjects 27_DISGUISE and 14_meng2 are excluded.
  5. Writes QC contact sheets (IR edges drawn over the registered visible crop).

Usage:
    python prep_align.py --src /path/to/IRIS --dst Data_aligned
"""
import argparse
import csv
import os
import re
from multiprocessing import Pool

import cv2
import numpy as np

# Global IR<-VIS transform: IR pixel (x, y) corresponds to VIS pixel (S*x+TX, S*y+TY)
S, TX, TY = 0.76, 36.0, 52.0
# IR active area (excludes the OSD text row, the colour bar and the bottom strip)
Y0, Y1, X0, X1 = 14, 218, 28, 318
OUT = 256

TRAIN_FOLDERS = {"ex1", "ex2", "2on", "lon", "off"}
TEST_FOLDERS = {"ex3", "ron"}
DARK_FOLDERS = {"dark"}
EXCLUDE_SUBJECTS = ("DISGUISE", "meng2")


def quant(x, bins=32):
    """Adaptive (percentile-range) quantisation -- robust to low-contrast frames."""
    lo, hi = np.percentile(x, 1), np.percentile(x, 99)
    return np.clip(((x - lo) / (hi - lo + 1e-6) * bins).astype(np.int32), 0, bins - 1)


def mutual_info(aq, bq, bins=32):
    """Mutual information between two images that were already quantised with quant()."""
    joint = np.bincount((aq * bins + bq).ravel(), minlength=bins * bins).astype(np.float64)
    p = joint.reshape(bins, bins) / joint.sum()
    px, py = p.sum(1, keepdims=True), p.sum(0, keepdims=True)
    nz = p > 0
    return float((p[nz] * np.log(p[nz] / (px @ py)[nz])).sum())


def warp_vis(vis, s, tx, ty, flags=cv2.INTER_LINEAR):
    """Resample a visible frame into IR coordinates: IR pixel (x, y) takes VIS pixel (s*x+tx, s*y+ty)."""
    M = np.array([[s, 0, tx], [0, s, ty]], np.float32)
    return cv2.warpAffine(vis, M, (320, 240), flags=flags | cv2.WARP_INVERSE_MAP)


def _prep_pair(ir_path, vis_path):
    ir = cv2.GaussianBlur(cv2.imread(ir_path, 0).astype(np.float32), (0, 0), 1.5)
    vis = cv2.GaussianBlur(cv2.cvtColor(cv2.imread(vis_path), cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.5)
    return ir, vis


def _mean_mi(pairs, s, tx, ty, step):
    """Mean MI over (ir, vis) pairs for one transform, on the IR active area subsampled by `step`."""
    return float(np.mean([mutual_info(quant(a[Y0:Y1:step, X0:X1:step]),
                                      quant(warp_vis(b, s, tx, ty)[Y0:Y1:step, X0:X1:step]))
                          for a, b in pairs]))


def estimate_subject_transform(task):
    """Stage 1: one similarity transform per subject (= per recording session),
    maximising the mean MI over up to `n_frames` of that subject's pairs.
    Averaging over many frames makes it robust to frames where the two cameras
    were not triggered at exactly the same moment."""
    subject, jobs, n_frames = task
    rng = np.random.default_rng(0)
    sel = [jobs[i] for i in rng.permutation(len(jobs))[:n_frames]]
    pairs = [_prep_pair(j["ir_src"], j["vis_src"]) for j in sel]
    # coarse search around the global transform: scale +-14 %, shifts +-36 px (images subsampled by 4)
    best = (-1.0, S, TX, TY)
    for scale_factor in np.arange(0.86, 1.141, 0.02):
        for dx in range(-36, 37, 3):
            for dy in range(-36, 37, 3):
                mi = _mean_mi(pairs, S * scale_factor, TX + dx, TY + dy, 4)
                if mi > best[0]:
                    best = (mi, S * scale_factor, TX + dx, TY + dy)
    # fine search around the coarse optimum: scale +-1 %, shifts +-3 px (images subsampled by 2)
    _, s0, tx0, ty0 = best
    best = (_mean_mi(pairs, s0, tx0, ty0, 2), s0, tx0, ty0)
    for scale_factor in (0.99, 1.0, 1.01):
        for dx in range(-3, 4):
            for dy in range(-3, 4):
                mi = _mean_mi(pairs, s0 * scale_factor, tx0 + dx, ty0 + dy, 2)
                if mi > best[0]:
                    best = (mi, s0 * scale_factor, tx0 + dx, ty0 + dy)
    v, s, tx, ty = best
    at_edge = abs(tx - TX) > 34 or abs(ty - TY) > 34 or not (0.865 * S < s < 1.135 * S)
    return subject, dict(scale=s, tx=tx, ty=ty, mi=v, at_edge=at_edge, n=len(pairs))


def refine(ir_gray, vis_gray, s, tx, ty, search=6, step=2):
    """Stage 2: small per-pair shift around the subject transform.
    Returns (tx, ty, mi, at_boundary)."""
    a = cv2.GaussianBlur(ir_gray.astype(np.float32), (0, 0), 1.5)
    b = cv2.GaussianBlur(vis_gray.astype(np.float32), (0, 0), 1.5)
    aq = quant(a[Y0:Y1:2, X0:X1:2])
    best = (-1.0, 0, 0)
    for dx in range(-search, search + 1, step):
        for dy in range(-search, search + 1, step):
            v = mutual_info(aq, quant(warp_vis(b, s, tx + dx, ty + dy)[Y0:Y1:2, X0:X1:2]))
            if v > best[0]:
                best = (v, dx, dy)
    v, dx, dy = best
    return tx + dx, ty + dy, v, (abs(dx) >= search or abs(dy) >= search)


def head_crop_box(ir_gray):
    """Square crop (side = active-area height) centred horizontally on the warm head blob."""
    act = cv2.GaussianBlur(ir_gray[Y0:Y1, X0:X1], (0, 0), 3)
    _, th = cv2.threshold(act, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(th)
    side = Y1 - Y0
    if n > 1:
        k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        top = lab[: int(0.6 * lab.shape[0])] == k          # head, not shoulders
        xs = np.nonzero(top)[1]
        cx = X0 + (xs.mean() if xs.size else (X1 - X0) / 2)
    else:
        cx = (X0 + X1) / 2
    x0 = int(round(np.clip(cx - side / 2, X0, X1 - side)))
    return x0, Y0, side


def split_of(folder):
    f = folder.lower()
    if f in TRAIN_FOLDERS:
        return "train"
    if f in TEST_FOLDERS:
        return "test"
    if f in DARK_FOLDERS:
        return "dark"
    return None


def list_pairs(src):
    subjects = []
    for d in os.listdir(src):
        if not os.path.isdir(os.path.join(src, d)) or any(e in d for e in EXCLUDE_SUBJECTS):
            continue
        m = re.match(r"^(\d+)_", d)
        if m:
            subjects.append((int(m.group(1)), d))
    subjects.sort()
    labels = {d: i for i, (_, d) in enumerate(subjects)}   # contiguous labels 0..N-1
    jobs = []
    for _, subj in subjects:
        for cat in ("Expression", "Illumination"):
            cdir = os.path.join(src, subj, cat)
            if not os.path.isdir(cdir):
                continue
            for folder in sorted(os.listdir(cdir)):
                split = split_of(folder)
                if split is None:
                    continue
                fdir = os.path.join(cdir, folder)
                for fn in sorted(os.listdir(fdir)):
                    if not re.match(r"^[Ll]-\d+\.bmp$", fn, re.I):
                        continue
                    vis = os.path.join(fdir, "V" + fn[1:])
                    if not os.path.exists(vis):           # unmatched frames exist in IRIS
                        continue
                    jobs.append(dict(subject=subj, label=labels[subj], category=cat, folder=folder,
                                     frame=fn[2:-4], split=split,
                                     ir_src=os.path.join(fdir, fn), vis_src=vis))
    return jobs, labels


def process(task):
    """Register, crop and save one pair; returns its row for pairs.csv."""
    job, dst, subj_T = task
    ir = cv2.imread(job["ir_src"], cv2.IMREAD_GRAYSCALE)
    vis = cv2.imread(job["vis_src"], cv2.IMREAD_COLOR)
    if ir is None or vis is None:
        return None
    rel = os.path.join(job["subject"], job["category"], job["folder"])
    os.makedirs(os.path.join(dst, rel), exist_ok=True)
    ir_out = os.path.join(rel, f"ir_{job['frame']}.png")
    vis_out = os.path.join(rel, f"vis_{job['frame']}.png")
    rec = dict(job)
    vis_gray = cv2.cvtColor(vis, cv2.COLOR_BGR2GRAY)
    T = subj_T[job["subject"]]
    s = T["scale"]
    if job["split"] == "dark":                         # visible is black: subject transform only
        tx, ty, v = T["tx"], T["ty"], np.nan
    else:
        tx, ty, v, _ = refine(ir, vis_gray, s, T["tx"], T["ty"])
    vis_w = warp_vis(vis, s, tx, ty, flags=cv2.INTER_CUBIC)
    x0, y0, side = head_crop_box(ir)
    ir_c = ir[y0:y0 + side, x0:x0 + side]
    vis_c = vis_w[y0:y0 + side, x0:x0 + side]
    cv2.imwrite(os.path.join(dst, ir_out), cv2.resize(ir_c, (OUT, OUT), interpolation=cv2.INTER_CUBIC))
    cv2.imwrite(os.path.join(dst, vis_out), cv2.resize(vis_c, (OUT, OUT), interpolation=cv2.INTER_CUBIC))
    rec.update(scale=round(s, 4), tx=round(tx, 2), ty=round(ty, 2), mi=round(v, 4), flagged=0,
               crop_x0=x0)            # flags are set afterwards by the MI outlier test
    rec.update(ir_path=ir_out, vis_path=vis_out)
    return rec


def contact_sheets(dst, rows, per_sheet=48):
    """QC: IR edges (red) drawn over the registered visible crop."""
    os.makedirs(os.path.join(dst, "_qc"), exist_ok=True)
    for start in range(0, len(rows), per_sheet):
        tiles = []
        for r in rows[start:start + per_sheet]:
            ir = cv2.imread(os.path.join(dst, r["ir_path"]), 0)
            vis = cv2.imread(os.path.join(dst, r["vis_path"]))
            e = cv2.Canny(cv2.GaussianBlur(ir, (0, 0), 2.5), 30, 70)
            o = vis.copy()
            o[e > 0] = (0, 0, 255)
            t = cv2.resize(o, (160, 160))
            col = (0, 0, 255) if int(r.get("flagged", 0)) else (0, 200, 0)
            cv2.putText(t, f"{r['label']}/{r['folder']}/{r['frame']}", (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, col, 1)
            tiles.append(t)
        while len(tiles) % 8:
            tiles.append(np.zeros_like(tiles[0]))
        grid = np.vstack([np.hstack(tiles[i:i + 8]) for i in range(0, len(tiles), 8)])
        cv2.imwrite(os.path.join(dst, "_qc", f"sheet_{start // per_sheet:03d}.jpg"), grid)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="root folder of the IRIS database (one folder per subject)")
    ap.add_argument("--dst", default="Data_aligned")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--no_qc", action="store_true")
    ap.add_argument("--frames_per_subject", type=int, default=24,
                    help="pairs used to estimate each subject's transform")
    ap.add_argument("--overrides", default="align_overrides.csv",
                    help="optional CSV: subject,scale,tx,ty -- replaces the estimate for that subject")
    args = ap.parse_args()

    jobs, labels = list_pairs(args.src)
    os.makedirs(args.dst, exist_ok=True)
    print(f"{len(labels)} subjects, {len(jobs)} pairs -> {args.dst}")

    subj_T = {}
    by_subj = {}
    for j in jobs:
        if j["split"] != "dark":
            by_subj.setdefault(j["subject"], []).append(j)
    print("Stage 1: estimating one IR<-VIS transform per subject ...")
    with Pool(args.workers) as pool:
        for subj, T in pool.imap_unordered(estimate_subject_transform,
                                           [(k, v, args.frames_per_subject) for k, v in by_subj.items()]):
            subj_T[subj] = T
            warn = "  <-- at search edge, check QC sheet" if T["at_edge"] else ""
            print(f"  {subj:14s} s={T['scale']:.3f} tx={T['tx']:6.1f} ty={T['ty']:6.1f} MI={T['mi']:.3f}{warn}")
    if os.path.exists(args.overrides):
        with open(args.overrides) as f:
            for r in csv.DictReader(f):
                subj_T[r["subject"]] = dict(scale=float(r["scale"]), tx=float(r["tx"]), ty=float(r["ty"]),
                                            mi=np.nan, at_edge=False, n=0)
                print(f"  override applied for {r['subject']}")
    with open(os.path.join(args.dst, "subject_transforms.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["subject", "scale", "tx", "ty", "mi", "at_edge"])
        for k, T in sorted(subj_T.items(), key=lambda kv: labels[kv[0]]):
            w.writerow([k, round(T["scale"], 4), round(T["tx"], 2), round(T["ty"], 2), round(T["mi"], 4), int(T["at_edge"])])
    print("Stage 2: per-pair refinement, crop and save ...")

    with Pool(args.workers) as pool:
        rows = [r for r in pool.imap(process, [(j, args.dst, subj_T) for j in jobs], chunksize=8) if r]

    # Flag pairs that are likely temporally out of sync: MI far below the subject's typical value
    # (MI < median - 3 * 1.4826 * MAD, i.e. a robust 3-sigma outlier test per subject)
    for subj in {r["subject"] for r in rows}:
        mis = np.array([r["mi"] for r in rows if r["subject"] == subj and r["split"] != "dark"])
        if mis.size < 4:
            continue
        med, mad = np.median(mis), np.median(np.abs(mis - np.median(mis))) + 1e-6
        for r in rows:
            if r["subject"] == subj and r["split"] != "dark" and r["mi"] < med - 3 * 1.4826 * mad:
                r["flagged"] = 1
    keys = ["subject", "label", "category", "folder", "frame", "split", "ir_path", "vis_path",
            "scale", "tx", "ty", "mi", "flagged", "crop_x0", "ir_src", "vis_src"]
    with open(os.path.join(args.dst, "pairs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    for sp in ("train", "test", "dark"):
        sub = [r for r in rows if r["split"] == sp]
        fl = sum(int(r.get("flagged", 0)) for r in sub)
        print(f"  {sp:5s}: {len(sub):5d} pairs, {fl} flagged")
    if not args.no_qc:
        contact_sheets(args.dst, [r for r in rows if r["split"] != "dark"])
        print(f"QC contact sheets written to {args.dst}/_qc (red label = flagged pair)")


if __name__ == "__main__":
    main()
