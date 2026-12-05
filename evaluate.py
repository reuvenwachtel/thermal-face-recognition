"""
evaluate.py -- held-out evaluation of IR -> visible translators and of the three
recognition approaches compared in the thesis.

Protocol (closed-set identification, 29 identities, fixed split from prep_align.py)
  train split : ex1, ex2, 2on, Lon, Off    test split : ex3, Ron (unseen sequences)
  dark split  : Illumination/Dark (visible camera is ~black) -- extra test only

  Feature extractors (frozen, never trained on this data):
    resnet50  : ImageNet ResNet-50
    facenet   : InceptionResnetV1 trained on CASIA-WebFace (facenet-pytorch).
                NOTE: the identity loss uses the VGGFace2-trained FaceNet, so the
                evaluation deliberately uses different weights / an unrelated net.
  A linear soft-max classifier is trained on train-split features and tested on
  test-split features; repeated over --seeds random initialisations.

  Protocols  (classifier trained on -> tested on)
    upper bound     VIS        -> VIS          visible-light recognition
    no translation  VIS        -> IR           visible gallery, raw thermal probe
    approach 1      IR         -> IR           recognise directly in thermal
    approach 2      VIS        -> G(IR)        domain transfer, classifier sees no fakes
    approach 3      G(IR)      -> G(IR)        classifier trained on generated images
    approach 3b     VIS+G(IR)  -> G(IR)        real + generated training images

  Image quality on the test split (non-flagged pairs): PSNR, SSIM, LPIPS (AlexNet).

Usage
  python evaluate.py --data Data_aligned --out results_all29 \
      --gen A_p2p=runs/A_p2p/G_final.pt  D_id=runs/D_hybrid_id/G_final.pt
  python evaluate.py --data Data_aligned --out results_heldout9 --subjects heldout \
      --gen A_unseen=runs/A_p2p_unseen/G_final.pt  D_unseen=runs/D_hybrid_id_unseen/G_final.pt
"""
import argparse
import csv
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.utils import save_image

from thesis_data import PairDataset, load_pairs, num_classes
from train_translator import build_generator


# ---------------------------------------------------------------- metrics
def psnr(x, y):                                   # x, y in [0, 1], (B, C, H, W)
    mse = ((x - y) ** 2).flatten(1).mean(1).clamp_min(1e-10)
    return 10 * torch.log10(1 / mse)


def ssim(x, y, win=11, sigma=1.5):                # per-image SSIM on luminance, x, y in [0, 1]
    w = torch.tensor([0.299, 0.587, 0.114], device=x.device).view(1, 3, 1, 1)
    x, y = (x * w).sum(1, keepdim=True), (y * w).sum(1, keepdim=True)
    g = torch.exp(-(torch.arange(win, device=x.device) - win // 2) ** 2 / (2 * sigma ** 2))
    g = (g / g.sum()).float()
    k = (g[:, None] * g[None, :]).view(1, 1, win, win)
    mu_x, mu_y = F.conv2d(x, k), F.conv2d(y, k)
    sxx = F.conv2d(x * x, k) - mu_x ** 2
    syy = F.conv2d(y * y, k) - mu_y ** 2
    sxy = F.conv2d(x * y, k) - mu_x * mu_y
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    m = ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (sxx + syy + c2))
    return m.flatten(1).mean(1)


# ---------------------------------------------------------------- feature extractors
class ResNetFeat(nn.Module):
    def __init__(self):
        super().__init__()
        from torchvision.models import resnet50, ResNet50_Weights
        m = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
        m.fc = nn.Identity()
        self.m = m.eval()
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):                          # x in [-1, 1], 1 or 3 channels
        x = x.repeat(1, 3 // x.shape[1], 1, 1)
        x = F.interpolate(x * 0.5 + 0.5, size=224, mode="bilinear", align_corners=False)
        return self.m((x - self.mean) / self.std)


class FaceNetFeat(nn.Module):
    def __init__(self):
        super().__init__()
        from facenet_pytorch import InceptionResnetV1
        self.m = InceptionResnetV1(pretrained="casia-webface").eval()

    def forward(self, x):
        x = x.repeat(1, 3 // x.shape[1], 1, 1)
        return self.m(F.interpolate(x, size=160, mode="bilinear", align_corners=False))


# ---------------------------------------------------------------- linear probe
def linear_probe(Xtr, ytr, n_cls, seed, epochs=200, lr=1e-3, wd=1e-4, dev="cpu"):
    """Train a soft-max linear classifier on standardised features; returns a scorer."""
    torch.manual_seed(seed)
    mu, sd = Xtr.mean(0, keepdim=True), Xtr.std(0, keepdim=True) + 1e-6
    Xn, y = ((Xtr - mu) / sd).to(dev), ytr.to(dev)
    clf = nn.Linear(Xn.shape[1], n_cls).to(dev)
    opt = torch.optim.Adam(clf.parameters(), lr=lr, weight_decay=wd)
    g = torch.Generator(device="cpu").manual_seed(seed)
    for _ in range(epochs):
        for idx in torch.randperm(len(Xn), generator=g).split(64):
            loss = F.cross_entropy(clf(Xn[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()

    def score(Xte, yte):
        with torch.no_grad():
            top = clf(((Xte - mu) / sd).to(dev)).topk(5, dim=1).indices
        hit = top.eq(yte.to(dev)[:, None])
        return {k: hit[:, :k].any(1).float().mean().item() for k in (1, 3, 5)}
    return score


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="Data_aligned")
    ap.add_argument("--out", default="results")
    ap.add_argument("--gen", nargs="*", default=[], help="name=path/to/G_final.pt")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--extractors", nargs="*", default=["resnet50", "facenet"])
    ap.add_argument("--subjects", choices=["all", "heldout"], default="all",
                    help="'heldout' = evaluate only on the identities in heldout_subjects.txt")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)

    rows = load_pairs(args.data, ("train", "test", "dark"), include_flagged=True, subjects=args.subjects)
    ds = PairDataset(args.data, rows)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=False, num_workers=4)
    split = np.array([r["split"] for r in rows])
    folder = np.array([r["folder"].lower() for r in rows])
    flagged = np.array([int(float(r.get("flagged") or 0)) for r in rows])
    labels = torch.tensor([r["label"] for r in rows])
    n_cls = num_classes(args.data, rows)
    print(f"evaluating {len(rows)} pairs of {n_cls} identities (subjects={args.subjects})")

    extractors = {}
    if "resnet50" in args.extractors:
        extractors["resnet50"] = ResNetFeat().to(dev)
    if "facenet" in args.extractors:
        extractors["facenet"] = FaceNetFeat().to(dev)
    import lpips
    lp = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()

    gens = {}
    for spec in args.gen:
        name, path = spec.split("=", 1)
        checkpoint = torch.load(path, map_location=dev)
        G = build_generator(checkpoint["cfg"]["arch"]).to(dev)
        G.load_state_dict(checkpoint["G"])
        gens[name] = G.eval()

    # ---- one pass over all images: features + image metrics + sample images
    feats = {e: {"IR": [], "VIS": [], **{g: [] for g in gens}} for e in extractors}
    img_m = {g: {"psnr": [], "ssim": [], "lpips": []} for g in gens}
    # six evenly spaced test pairs for the qualitative grid
    test_idx = np.nonzero(split == "test")[0]
    sample_idx = set(test_idx[np.linspace(0, len(test_idx) - 1, 6).astype(int)].tolist())
    samples = {"IR": [], "VIS": [], **{g: [] for g in gens}}
    with torch.no_grad():
        for ir, vis, _, idx in dl:
            ir, vis = ir.to(dev), vis.to(dev)
            fakes = {g: G(ir).float().clamp(-1, 1) for g, G in gens.items()}
            for e, fx in extractors.items():
                feats[e]["IR"].append(fx(ir).cpu())
                feats[e]["VIS"].append(fx(vis).cpu())
                for g, f in fakes.items():
                    feats[e][g].append(fx(f).cpu())
            for g, f in fakes.items():
                img_m[g]["psnr"].append(psnr(f * 0.5 + 0.5, vis * 0.5 + 0.5).cpu())
                img_m[g]["ssim"].append(ssim(f * 0.5 + 0.5, vis * 0.5 + 0.5).cpu())
                img_m[g]["lpips"].append(lp(f, vis).flatten().cpu())
            for j, i in enumerate(idx.tolist()):
                if i in sample_idx:
                    samples["IR"].append(ir[j].repeat(3, 1, 1).cpu())
                    samples["VIS"].append(vis[j].cpu())
                    for g, f in fakes.items():
                        samples[g].append(f[j].cpu())
    for e in feats:
        for k in feats[e]:
            feats[e][k] = torch.cat(feats[e][k])

    # ---- image quality (test split, well-registered pairs only)
    m_test = (split == "test") & (flagged == 0)
    with open(os.path.join(args.out, "image_metrics.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["generator", "n", "psnr_mean", "psnr_std", "ssim_mean", "ssim_std", "lpips_mean", "lpips_std"])
        for g in gens:
            vals = [torch.cat(img_m[g][k]).numpy()[m_test] for k in ("psnr", "ssim", "lpips")]
            w.writerow([g, int(m_test.sum())] + [f"{v:.4f}" for x in vals for v in (x.mean(), x.std())])
            print(f"{g:12s} PSNR {vals[0].mean():.2f}  SSIM {vals[1].mean():.3f}  LPIPS {vals[2].mean():.3f}")

    # ---- recognition
    def mask(condition):
        return torch.from_numpy(np.asarray(condition, dtype=bool))
    tr = mask(split == "train")
    test_sets = {"test": mask(split == "test"),
                 "test_ex3": mask((split == "test") & (folder == "ex3")),
                 "test_Ron": mask((split == "test") & (folder == "ron")),
                 "dark": mask(split == "dark")}
    out_rows = []

    def run(ext, gname, protocol, Xtr, ytr, Xall):
        """Train the linear classifier on (Xtr, ytr) for every seed and score it on each test set of Xall."""
        scorers = [linear_probe(Xtr, ytr, n_cls, s, dev=dev) for s in range(args.seeds)]
        for ts, m in test_sets.items():
            if m.sum() == 0:
                continue
            res = [sc(Xall[m], labels[m]) for sc in scorers]
            r = {k: (np.mean([x[k] for x in res]), np.std([x[k] for x in res])) for k in (1, 3, 5)}
            out_rows.append([ext, gname, protocol, ts, len(ytr), int(m.sum())] +
                            [f"{v:.4f}" for k in (1, 3, 5) for v in r[k]])
            print(f"  {ext:8s} {gname:10s} {protocol:22s} {ts:9s} rank-1 {r[1][0]:.3f} +- {r[1][1]:.3f}")

    ytr = labels[tr]
    for e, fe in feats.items():
        run(e, "-", "upper: VIS->VIS", fe["VIS"][tr], ytr, fe["VIS"])
        run(e, "-", "none: VIS->IR", fe["VIS"][tr], ytr, fe["IR"])
        run(e, "-", "A1: IR->IR", fe["IR"][tr], ytr, fe["IR"])
        for g in gens:
            run(e, g, "A2: VIS->G(IR)", fe["VIS"][tr], ytr, fe[g])
            run(e, g, "A3: G(IR)->G(IR)", fe[g][tr], ytr, fe[g])
            run(e, g, "A3b: VIS+G(IR)->G(IR)", torch.cat([fe["VIS"][tr], fe[g][tr]]), torch.cat([ytr, ytr]), fe[g])
    with open(os.path.join(args.out, "recognition.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["extractor", "generator", "protocol", "test_set", "n_train", "n_test",
                    "rank1_mean", "rank1_std", "rank3_mean", "rank3_std", "rank5_mean", "rank5_std"])
        w.writerows(out_rows)

    # ---- qualitative grid: rows = IR, each generator, real visible
    if gens:
        order = ["IR"] + list(gens) + ["VIS"]
        grid = torch.cat([torch.stack(samples[k]) for k in order])
        save_image(grid * 0.5 + 0.5, os.path.join(args.out, "samples_grid.png"), nrow=len(samples["IR"]), padding=2)
        with open(os.path.join(args.out, "samples_grid_rows.txt"), "w") as f:
            f.write("\n".join(order))

    # ---- bar chart of rank-1 on the test split
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        for e in feats:
            rs = [r for r in out_rows if r[0] == e and r[3] == "test"]
            lab = [r[2] if r[1] == "-" else f"{r[2]}\n[{r[1]}]" for r in rs]
            mu = [float(r[6]) for r in rs]
            sd = [float(r[7]) for r in rs]
            plt.figure(figsize=(max(8, 0.55 * len(rs)), 4.5))
            plt.bar(range(len(rs)), mu, yerr=sd, color="#4a78b5", capsize=3)
            plt.xticks(range(len(rs)), lab, rotation=75, ha="right", fontsize=7)
            plt.ylabel("Rank-1 accuracy (test split)")
            plt.ylim(0, 1)
            plt.title(f"Identification accuracy -- {e} features")
            plt.grid(axis="y", alpha=0.3)
            plt.tight_layout()
            plt.savefig(os.path.join(args.out, f"rank1_{e}.png"), dpi=200)
            plt.close()
    except Exception as ex:                        # plotting is optional
        print("plot skipped:", ex)
    print("results written to", args.out)


if __name__ == "__main__":
    main()
