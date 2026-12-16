#!/usr/bin/env bash
# Phase 9 — the remaining experiments for the paper, one sequential chain on one GPU.
#
#   P0-a  ParT with the published 17 jet-relative features   10M x 3 seeds   tag std17
#   P0-b  LorentzParT with the mis-fed embed_vector           10M x 3 seeds   tag mvoff
#   P1-a  raw-input ParT + longitudinal-boost augmentation    10M x 3 seeds   tag aug
#   P2    test-set AUC/rejection + frame robustness for every 10M scratch cell
#   P1-b  two more 100M seeds of ParT and LorentzParT scratch  tag fixed
#   P2    test-set AUC/rejection + frame robustness for the three 100M seeds
#
# Resumable: training cells that finished are skipped, unfinished ones resume from their last epoch,
# and an eval whose output CSV exists is skipped. After a server restart, start this script again.
#
#   nohup bash experiments/phase9_paper/run_paper_exps.sh > paper_exps.log 2>&1 &

set -u
cd "$(dirname "$0")/../.."

TRAIN10=${TRAIN10:-/home/jovyan/shared/usiddiqui/LPTJ_100M/train_10M}
TRAIN100=${TRAIN100:-/home/jovyan/shared/usiddiqui/LPTJ_100M/train_100M}
VAL=${VAL:-/home/jovyan/LPTJ/data/val_5M/val_5M}
TEST=${TEST:-/home/jovyan/shared/usiddiqui/LPTJ_100M/test_20M}
AUG=2.0                       # boost augmentation y ~ U(-2, 2), covering the evaluated range y <= 2
SEEDS="42 123 456"
R=experiments/phase7_scaling/results

SWEEP="python experiments/phase7_scaling/run_phase7.py --val-dir $VAL --nproc 1 --protocols scratch --common-scale"
TEN="--train-dir $TRAIN10 --scale 10m --seeds $SEEDS --steps-per-epoch 20000 --num-epochs 4"

step() { echo; echo "=================== $(date '+%F %T')  $*"; }

# eval_auc on the test set unless its CSV exists. Args: out-csv, then eval_auc flags.
auc() { local out=$1; shift
  if [ -f "$out" ]; then echo "[skip] $out exists"; return; fi
  python experiments/phase7_scaling/eval_auc.py --val-dir "$TEST" --protocols scratch --out "$out" "$@"; }
# eval_frames on the test set unless its CSV exists.
frames() { local out=$1; shift
  if [ -f "$out" ]; then echo "[skip] $out exists"; return; fi
  python experiments/phase7_scaling/eval_frames.py --val-dir "$TEST" --protocols scratch --out "$out" "$@"; }

step "P0-a  ParT, published 17 features, 10M"
$SWEEP $TEN --models part --features 17 --tag std17
step "P0-b  LorentzParT, mis-fed embed_vector (no --cartesian-mv), 10M"
$SWEEP $TEN --models lorentzpart --tag mvoff
step "P1-a  ParT + boost augmentation, 10M"
$SWEEP $TEN --models part --boost-aug $AUG --tag aug

step "P2  10M test-set evals"
# 5M test jets (500k QCD) per 10M model: rejection to ~5-15% and about a quarter of the full-set time
auc $R/eval_10m_fixed_test5M.csv --scale 10m --seeds $SEEDS --tag fixed --common-scale --cartesian-mv --max-jets 5000000
auc $R/eval_10m_std17_test5M.csv --scale 10m --seeds $SEEDS --tag std17 --common-scale --features 17 --models part --max-jets 5000000
auc $R/eval_10m_mvoff_test5M.csv --scale 10m --seeds $SEEDS --tag mvoff --common-scale --models lorentzpart --max-jets 5000000
auc $R/eval_10m_aug_test5M.csv   --scale 10m --seeds $SEEDS --tag aug   --common-scale --models part --max-jets 5000000
frames $R/frames_10m_fixed_test.csv --scale 10m --seeds $SEEDS --tag fixed --common-scale --cartesian-mv
frames $R/frames_10m_std17_test.csv --scale 10m --seeds $SEEDS --tag std17 --common-scale --features 17 --models part
frames $R/frames_10m_mvoff_test.csv --scale 10m --seeds $SEEDS --tag mvoff --common-scale --models lorentzpart
frames $R/frames_10m_aug_test.csv   --scale 10m --seeds $SEEDS --tag aug   --common-scale --models part

step "P1-b  100M seeds 123 456, ParT and LorentzParT scratch"
$SWEEP --train-dir $TRAIN100 --scale 100m --seeds 123 456 --models part lorentzpart \
    --steps-per-epoch 20000 --num-epochs 30 --cartesian-mv --tag fixed

step "P2  100M test-set evals (full 20M test set)"
auc $R/eval_100m_fixed_test20M_3seeds.csv --scale 100m --seeds $SEEDS --tag fixed --common-scale --cartesian-mv --max-jets 20000000
frames $R/frames_100m_fixed_test.csv --scale 100m --seeds $SEEDS --tag fixed --common-scale --cartesian-mv

step "ALL DONE"
