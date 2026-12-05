# Thermal Face Recognition via Thermal-to-Visible Translation

Code for the M.Sc. thesis of Reuven Wachtel, Electro-Optical Engineering, Ben-Gurion University of the Negev, supervised by Prof. Yitzhak Yitzhaky.

The thesis compares three ways of recognising faces from long-wave infrared (LWIR) images:

1. **Approach 1:** recognition directly on the thermal image.
2. **Approach 2:** translation of the thermal image into a visible image, followed by a recogniser trained on real visible images.
3. **Approach 3:** translation, followed by a recogniser trained on the generated images.

The experiments use the IRIS thermal/visible face database (OTCBVS Dataset 02).

## Repository structure

| File | Purpose | Thesis |
|---|---|---|
| `prep_align.py` | Registers every visible frame to its thermal frame with a two-stage mutual-information search: one similarity transform per subject, then a small per-pair shift. Flags out-of-sync pairs, crops the head (Otsu thresholding) and writes the fixed train/test/dark split and QC contact sheets. | Ch. 3 |
| `make_heldout.py` | Chooses the identities held out from generator training. | Ch. 7 |
| `thesis_data.py` | Dataset of the registered pairs, with paired augmentation. | — |
| `thesis_models.py` | Pix2Pix baseline, the proposed `HybridTransUNet` generator, the PatchGAN / multi-scale discriminators and the losses (hinge, feature matching, LPIPS, identity). | Ch. 4 |
| `train_translator.py` | Trains a generator (`--preset p2p` or `--preset hybrid_id`). | Ch. 4–5 |
| `evaluate.py` | Image metrics (PSNR, SSIM, LPIPS) and the recognition protocols (frozen ResNet-50 / FaceNet features with a linear classifier, 5 seeds). | Ch. 5–7 |
| `run_experiments.sh` | The full pipeline behind the reported results. | — |

## Setup

```bash
pip install -r requirements.txt
pip install facenet-pytorch --no-deps    # its pinned requirements would downgrade torch
```

The models were trained on a single 4 GB GPU (RTX 3050 Laptop) with bf16 autocast.

## Data

Obtain the IRIS database from the OTCBVS benchmark collection. The scripts expect one folder per subject (`<n>_<name>/Expression/ex1 …` and `<n>_<name>/Illumination/2on …`), containing `L-*.bmp` (LWIR) and `V-*.bmp` (visible) frames. The data is not included in this repository.

## Running

```bash
bash run_experiments.sh /path/to/IRIS
```

This runs the following steps:

1. `prep_align.py` builds `Data_aligned/`. Check `Data_aligned/_qc/*.jpg`: the red IR edges should follow the outline of the face. A subject's transform can be overridden with `align_overrides.csv` (`subject,scale,tx,ty`).
2. `make_heldout.py` holds out 9 identities (seed 0).
3. It trains four generators: Pix2Pix and the hybrid model, each on all 29 identities and on the 20 remaining identities.
4. It evaluates on all 29 identities (`results_all29/`) and on the 9 held-out identities (`results_heldout9/`).

Each generator can also be trained on its own, for example the Pix2Pix baseline:

```bash
python train_translator.py --preset p2p --data Data_aligned --out runs/A_p2p
```

To check memory use and speed before a long run:

```bash
python train_translator.py --preset hybrid_id --data Data_aligned --out runs/_smoke --smoke
```

Training can be resumed with `--resume`.

## Pretrained weights

The four trained generators behind the reported results are not public: they were trained on identifiable faces from the IRIS database, and the generators reproduce the appearance of the people they were trained on. They are kept in a private repository and are available on request, subject to the IRIS terms of use:

| File | Generator | Trained on |
|---|---|---|
| `A_p2p.pt` | Pix2Pix | all 29 identities |
| `D_hybrid_id.pt` | HybridTransUNet | all 29 identities |
| `A_p2p_unseen.pt` | Pix2Pix | 20 identities (9 held out) |
| `D_hybrid_id_unseen.pt` | HybridTransUNet | 20 identities (9 held out) |

With access to that repository, this places them where `run_experiments.sh` and `evaluate.py` expect them (training is then skipped):

```bash
for r in A_p2p D_hybrid_id A_p2p_unseen D_hybrid_id_unseen; do
  mkdir -p runs/$r
  gh release download v1.0 -R reuvenwachtel/thermal-face-recognition-weights -p "$r.pt" -O runs/$r/G_final.pt
done
```

`SHA256SUMS` in the release lists the checksum of each file.

## Main results

Rank-1 identification on the test sequences, using FaceNet (CASIA-WebFace) features (%):

| Protocol | 29 identities, generator saw them | 9 identities, generator did not see them |
|---|---|---|
| Approach 1: IR → IR | 99.2 | 98.3 |
| No translation: visible → IR | 16.2 | 36.4 |
| Approach 2, Pix2Pix | 31.2 | 31.7 |
| Approach 2, hybrid | 99.8 | 48.2 |
| Approach 3, Pix2Pix | 83.5 | 90.2 |
| Approach 3, hybrid | 99.7 | 95.1 |

See the thesis for the full results, including ResNet-50 features, darkness tests and image-quality metrics.
