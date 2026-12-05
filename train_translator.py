"""
train_translator.py -- train an IR -> visible face translator on the registered IRIS pairs.

Presets
  p2p        Pix2Pix baseline: U-Net + 70x70 PatchGAN, BCE, L1 x100
  hybrid_id  proposed model: HybridTransUNet + multi-scale spectral-norm PatchGAN,
             hinge loss, feature matching x10, L1 x10, LPIPS x1, identity loss x2
             (frozen FaceNet / VGGFace2)

Examples
  python train_translator.py --preset hybrid_id --data Data_aligned --out runs/_smoke --smoke
  python train_translator.py --preset p2p       --data Data_aligned --out runs/A_p2p
  python train_translator.py --preset hybrid_id --data Data_aligned --out runs/D_hybrid_id
  python train_translator.py --preset hybrid_id --data Data_aligned --out runs/D_hybrid_id_unseen --subjects seen
  (add --resume to continue an interrupted run)
"""
import argparse
import csv
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.utils import save_image

from thesis_data import PairDataset, load_pairs
from thesis_models import (Pix2PixUNet, HybridTransUNet, PatchDiscriminator, MultiScaleDiscriminator,
                           d_hinge, g_hinge, feature_matching, LPIPSLoss, IdentityLoss, count_params)

PRESETS = {
    "p2p":         dict(arch="pix2pix", disc="patch", gan="bce", l1=100.0, lpips=0.0, fm=0.0, id=0.0,
                        batch=1, lr_g=2e-4, lr_d=2e-4),
    "hybrid_id":   dict(arch="hybrid", disc="multiscale", gan="hinge", l1=10.0, lpips=1.0, fm=10.0, id=2.0,
                        batch=2, lr_g=1e-4, lr_d=2e-4),
}


def build_generator(arch):
    return Pix2PixUNet() if arch == "pix2pix" else HybridTransUNet()


def lr_factor(epoch, epochs, decay_from):
    """Learning-rate multiplier: constant until decay_from, then linear decay to 0 at the last epoch."""
    if epoch < decay_from:
        return 1.0
    return max(0.0, 1 - (epoch - decay_from) / max(1, epochs - decay_from))


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=PRESETS, required=True)
    ap.add_argument("--data", default="Data_aligned")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--decay_from", type=int, default=None, help="epoch where linear LR decay starts (default epochs/2)")
    ap.add_argument("--include_flagged", action="store_true", help="also train on pairs flagged as misaligned")
    ap.add_argument("--subjects", choices=["all", "seen"], default="all",
                    help="'seen' = train only on subjects NOT listed in heldout_subjects.txt (unseen-identity experiment)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--sample_every", type=int, default=5)
    ap.add_argument("--ckpt_every", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="run a few iterations, report memory/speed, exit")
    ap.add_argument("--no_bf16", action="store_true")
    # optional overrides of preset values
    for k in ("l1", "lpips", "fm", "id", "lr_g", "lr_d"):
        ap.add_argument(f"--{k}", type=float, default=None)
    ap.add_argument("--batch", type=int, default=None)
    args = ap.parse_args()
    cfg = dict(PRESETS[args.preset])
    for k in ("l1", "lpips", "fm", "id", "lr_g", "lr_d", "batch"):
        if getattr(args, k) is not None:
            cfg[k] = getattr(args, k)
    cfg.update(preset=args.preset, data=args.data, epochs=args.epochs, seed=args.seed,
               decay_from=args.decay_from if args.decay_from is not None else args.epochs // 2,
               include_flagged=args.include_flagged, subjects=args.subjects)
    return args, cfg


def main():
    args, cfg = parse()
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = dev == "cuda" and not args.no_bf16 and torch.cuda.is_bf16_supported()
    amp = torch.autocast(device_type=dev, dtype=torch.bfloat16, enabled=use_bf16)
    os.makedirs(os.path.join(args.out, "samples"), exist_ok=True)
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    # ---------------- data ----------------
    subjects = cfg["subjects"]
    train_rows = load_pairs(cfg["data"], ("train",), include_flagged=cfg["include_flagged"], subjects=subjects)
    # the sample images show held-out identities when training on 'seen' only
    sample_subjects = "heldout" if subjects == "seen" else "all"
    test_rows = load_pairs(cfg["data"], ("test",), include_flagged=False, subjects=sample_subjects)
    train_ds = PairDataset(cfg["data"], train_rows, augment=True)
    dl = DataLoader(train_ds, batch_size=cfg["batch"], shuffle=True, num_workers=args.workers,
                    drop_last=True, pin_memory=(dev == "cuda"), persistent_workers=args.workers > 0)
    fixed_idx = np.linspace(0, len(test_rows) - 1, 8).astype(int)       # fixed test pairs for samples
    sample_ds = PairDataset(cfg["data"], test_rows)
    fixed_ir = torch.stack([sample_ds[i][0] for i in fixed_idx]).to(dev)
    fixed_vis = torch.stack([sample_ds[i][1] for i in fixed_idx]).to(dev)
    print(f"subjects {subjects}  train pairs {len(train_rows)} ({len({r['subject'] for r in train_rows})} identities)  "
          f"sample pairs {len(test_rows)}  device {dev}  bf16 {use_bf16}")

    # ---------------- models ----------------
    G = build_generator(cfg["arch"]).to(dev)
    D = (PatchDiscriminator() if cfg["disc"] == "patch" else MultiScaleDiscriminator()).to(dev)
    print(f"G {cfg['arch']}: {count_params(G):.1f} M params   D {cfg['disc']}: {count_params(D):.1f} M params")
    opt_g = torch.optim.Adam(G.parameters(), lr=cfg["lr_g"], betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(D.parameters(), lr=cfg["lr_d"], betas=(0.5, 0.999))
    def decay(epoch):
        return lr_factor(epoch, cfg["epochs"], cfg["decay_from"])
    sch_g = torch.optim.lr_scheduler.LambdaLR(opt_g, decay)
    sch_d = torch.optim.lr_scheduler.LambdaLR(opt_d, decay)
    bce = nn.BCEWithLogitsLoss()
    lpips_fn = LPIPSLoss("vgg").to(dev) if cfg["lpips"] > 0 else None
    id_fn = IdentityLoss("vggface2").to(dev) if cfg["id"] > 0 else None

    start = 0
    last_ckpt = os.path.join(args.out, "last.pt")
    if args.resume and os.path.exists(last_ckpt):
        saved = torch.load(last_ckpt, map_location=dev)
        G.load_state_dict(saved["G"])
        D.load_state_dict(saved["D"])
        opt_g.load_state_dict(saved["opt_g"])
        opt_d.load_state_dict(saved["opt_d"])
        sch_g.load_state_dict(saved["sch_g"])
        sch_d.load_state_dict(saved["sch_d"])
        start = saved["epoch"] + 1
        print(f"resumed from epoch {start}")

    log_path = os.path.join(args.out, "log.csv")
    if start == 0 and not args.smoke:
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "lr_g", "loss_d", "g_adv", "g_l1", "g_lpips", "g_fm", "g_id", "sec"])

    # ---------------- training ----------------
    for ep in range(start, cfg["epochs"]):
        G.train()
        D.train()
        t0 = time.time()
        loss_sums = np.zeros(6)          # loss_d, g_adv, g_l1, g_lpips, g_fm, g_id (same order as log.csv)
        n_iters = 0
        if dev == "cuda":
            torch.cuda.reset_peak_memory_stats()
        for it, (ir, vis, _, _) in enumerate(dl):
            ir, vis = ir.to(dev, non_blocking=True), vis.to(dev, non_blocking=True)

            # ---- discriminator ----
            with amp:
                fake = G(ir)
                if cfg["gan"] == "bce":
                    pr, pf = D(ir, vis), D(ir, fake.detach())
                    loss_d = 0.5 * (bce(pr.float(), torch.ones_like(pr, dtype=torch.float32)) +
                                    bce(pf.float(), torch.zeros_like(pf, dtype=torch.float32)))
                else:
                    loss_d = d_hinge(D(ir, vis), D(ir, fake.detach()))
            opt_d.zero_grad(set_to_none=True)
            loss_d.float().backward()
            opt_d.step()

            # ---- generator ----
            with amp:
                if cfg["gan"] == "bce":
                    pf = D(ir, fake)
                    g_adv = bce(pf.float(), torch.ones_like(pf, dtype=torch.float32))
                    g_fm = torch.zeros((), device=dev)
                else:
                    outs_f = D(ir, fake)
                    g_adv = g_hinge(outs_f)
                    if cfg["fm"] > 0:
                        with torch.no_grad():
                            outs_r = D(ir, vis)
                        g_fm = feature_matching(outs_r, outs_f)
                    else:
                        g_fm = torch.zeros((), device=dev)
                g_l1 = F.l1_loss(fake.float(), vis)
                g_lp = lpips_fn(fake, vis) if lpips_fn is not None else torch.zeros((), device=dev)
                g_id = id_fn(fake, vis) if id_fn is not None else torch.zeros((), device=dev)
                loss_g = (g_adv + cfg["l1"] * g_l1 + cfg["lpips"] * g_lp + cfg["fm"] * g_fm + cfg["id"] * g_id)
            opt_g.zero_grad(set_to_none=True)
            loss_g.float().backward()
            opt_g.step()

            loss_sums += np.array([loss_d.item(), g_adv.item(), g_l1.item(), g_lp.item(), float(g_fm), g_id.item()])
            n_iters += 1
            # smoke test: time iterations 5-24, skipping the slow warm-up (cuDNN autotuning, worker start-up)
            if args.smoke and it == 4:
                t_warm = time.time()
            if args.smoke and it == 24:
                dt = (time.time() - t_warm) / 20
                mem = torch.cuda.max_memory_allocated() / 2 ** 30 if dev == "cuda" else float("nan")
                print(f"SMOKE OK  {dt:.3f} s/iter  ->  ~{dt * len(dl) / 60:.1f} min/epoch "
                      f"(~{dt * len(dl) * cfg['epochs'] / 3600:.1f} h for {cfg['epochs']} epochs)   "
                      f"peak GPU memory {mem:.2f} GB")
                return

        sch_g.step()
        sch_d.step()
        mean_losses = loss_sums / max(n_iters, 1)
        sec = time.time() - t0
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([ep, f"{sch_g.get_last_lr()[0]:.2e}", *[f"{v:.4f}" for v in mean_losses], f"{sec:.0f}"])
        d, adv, l1, lp, fm, idl = mean_losses
        print(f"ep {ep:3d}  D {d:.3f}  adv {adv:.3f}  L1 {l1:.4f}  lpips {lp:.3f}  fm {fm:.3f}  id {idl:.3f}  ({sec:.0f}s)")

        if ep % args.sample_every == 0 or ep == cfg["epochs"] - 1:
            G.eval()
            with torch.no_grad(), amp:
                generated = G(fixed_ir).float()
            grid = torch.cat([fixed_ir.repeat(1, 3, 1, 1), generated, fixed_vis])        # rows: IR / generated / real
            save_image(grid * 0.5 + 0.5, os.path.join(args.out, "samples", f"epoch_{ep:03d}.png"), nrow=8)
        state = dict(G=G.state_dict(), D=D.state_dict(), opt_g=opt_g.state_dict(), opt_d=opt_d.state_dict(),
                     sch_g=sch_g.state_dict(), sch_d=sch_d.state_dict(), epoch=ep, cfg=cfg)
        torch.save(state, last_ckpt)
        if (ep + 1) % args.ckpt_every == 0:
            torch.save(dict(G=G.state_dict(), cfg=cfg, epoch=ep), os.path.join(args.out, f"G_epoch_{ep:03d}.pt"))

    torch.save(dict(G=G.state_dict(), cfg=cfg, epoch=cfg["epochs"] - 1), os.path.join(args.out, "G_final.pt"))
    print("done ->", os.path.join(args.out, "G_final.pt"))


if __name__ == "__main__":
    main()
