#!/usr/bin/env bash
# Full pipeline used for the thesis results.
#   bash run_experiments.sh /path/to/IRIS
# Every training run can be stopped and continued by re-running its command with --resume;
# runs that already have G_final.pt are skipped.
set -e
SRC=${1:?usage: bash run_experiments.sh /path/to/IRIS}
DATA=Data_aligned
EPOCHS=100

# 1. registration, cropping and fixed split (check $DATA/_qc/*.jpg afterwards)
[ -f $DATA/pairs.csv ] || python prep_align.py --src "$SRC" --dst $DATA

# 2. choose the 9 identities held out from generator training (unseen-identity experiment)
[ -f $DATA/heldout_subjects.txt ] || python make_heldout.py --data $DATA --n 9 --seed 0

# 3. generators trained on all 29 identities
[ -f runs/A_p2p/G_final.pt ]       || python train_translator.py --preset p2p       --data $DATA --out runs/A_p2p       --epochs $EPOCHS
[ -f runs/D_hybrid_id/G_final.pt ] || python train_translator.py --preset hybrid_id --data $DATA --out runs/D_hybrid_id --epochs $EPOCHS

# 4. the same generators trained without the 9 held-out identities
[ -f runs/A_p2p_unseen/G_final.pt ]       || python train_translator.py --preset p2p       --data $DATA --out runs/A_p2p_unseen       --epochs $EPOCHS --subjects seen
[ -f runs/D_hybrid_id_unseen/G_final.pt ] || python train_translator.py --preset hybrid_id --data $DATA --out runs/D_hybrid_id_unseen --epochs $EPOCHS --subjects seen

# 5. evaluation on all 29 identities (thesis, Chapter 6)
python evaluate.py --data $DATA --out results_all29 \
  --gen A_p2p=runs/A_p2p/G_final.pt D_id=runs/D_hybrid_id/G_final.pt

# 6. evaluation on the 9 held-out identities, seen vs. unseen generators (thesis, Chapter 7)
python evaluate.py --data $DATA --out results_heldout9 --subjects heldout \
  --gen A_seen=runs/A_p2p/G_final.pt D_seen=runs/D_hybrid_id/G_final.pt \
        A_unseen=runs/A_p2p_unseen/G_final.pt D_unseen=runs/D_hybrid_id_unseen/G_final.pt
echo "done"
