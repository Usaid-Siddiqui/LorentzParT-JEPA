#!/usr/bin/env bash
# Phase 9 — the remaining experiments for the paper.
#
#   P0-a  ParT with the published 17 jet-relative features   10M x 3 seeds   tag std17
#   P0-b  LorentzParT with the mis-fed embed_vector           10M x 3 seeds   tag mvoff
#   P1-a  raw-input ParT + longitudinal-boost augmentation    10M x 3 seeds   tag aug
#   P1-b  two more 100M seeds of ParT and LorentzParT scratch  tag fixed
#   P2    test-set AUC/rejection + frame robustness for every scratch cell
#   P3-a  LorentzParT + the same boost augmentation           10M x 3 seeds   tag aug
#   P3-b  raw-input ParT + boost augmentation                100M x 3 seeds   tag aug
#
# Usage: run_paper_exps.sh [stage ...]   (no stage = all of them, in order, on one GPU)
#   stages: smoke train10_std17 frames10_early train10_mvoff train10_aug eval10
#           train100_part_s123 train100_part_s456 train100_lpt_s123 train100_lpt_s456 eval100
#           train10_lptaug eval10_lptaug train100_aug_s42 train100_aug_s123 train100_aug_s456 eval100_aug
# On the UA cluster, condor/stage.sub runs the given stages in order as ONE single-GPU job.
#
# Resumable: training cells that finished are skipped, unfinished ones resume from their last epoch,
# and an eval whose output CSV exists is skipped. A stopped run is resumed by starting it again.

set -u
cd "$(dirname "$0")/../.."

# The original train_10M links point through /home/jovyan/shared, which jobs cannot see; this copy
# of the links points at the same train_100M files through /shared.
TRAIN10=${TRAIN10:-/shared/usiddiqui/lptj_paper/train_10M}
TRAIN100=${TRAIN100:-/shared/usiddiqui/LPTJ_100M/train_100M}
VAL=${VAL:-/shared/usiddiqui/val_5M}
TEST=${TEST:-/shared/usiddiqui/LPTJ_100M/test_20M}
AUG=2.0                       # boost augmentation y ~ U(-2, 2), covering the evaluated range y <= 2
SEEDS="42 123 456"
R=experiments/phase7_scaling/results
PY=${PY:-python}

SWEEP="run $PY experiments/phase7_scaling/run_phase7.py --val-dir $VAL --nproc 1 --protocols scratch --common-scale"
TEN="--train-dir $TRAIN10 --scale 10m --seeds $SEEDS --steps-per-epoch 20000 --num-epochs 4"

step() { echo; echo "=================== $(date '+%F %T')  $*"; }
# Run a command; on failure log it and count it, so the job exits nonzero (and HTCondor holds it).
NFAIL=0
run() { "$@"; local rc=$?; [ $rc -eq 0 ] || { NFAIL=$((NFAIL + 1)); echo "[FAILED] exit $rc from: $*"; }; }

# eval_auc on the test set unless its CSV exists. Args: out-csv, then eval_auc flags.
auc() { local out=$1; shift
  if [ -f "$out" ]; then echo "[skip] $out exists"; return; fi
  run $PY experiments/phase7_scaling/eval_auc.py --val-dir "$TEST" --protocols scratch --out "$out" "$@"; }
# eval_frames on the test set unless its CSV exists.
frames() { local out=$1; shift
  if [ -f "$out" ]; then echo "[skip] $out exists"; return; fi
  run $PY experiments/phase7_scaling/eval_frames.py --val-dir "$TEST" --protocols scratch --out "$out" "$@"; }

smoke() {
  step "smoke: GPU, unit tests, 300 real training steps (17 features), eval on real test jets"
  run $PY -c "import torch; print('torch', torch.__version__, torch.cuda.get_device_name(0))"
  run $PY experiments/phase9_paper/test_paper_exps.py
  local t0=$SECONDS
  $SWEEP --train-dir $TRAIN10 --scale smoke --seeds 1 --models part --features 17 \
      --steps-per-epoch 300 --num-epochs 1 --tag smoke
  echo "[smoke] 300 training steps + validation took $((SECONDS - t0)) s"
  run $PY experiments/phase7_scaling/eval_auc.py --val-dir "$TEST" --protocols scratch --models part \
      --scale smoke --seeds 1 --tag smoke --features 17 --common-scale --max-jets 20000 --out /tmp/smoke_auc.csv
  run $PY experiments/phase7_scaling/eval_frames.py --val-dir "$TEST" --protocols scratch --models part \
      --scale smoke --seeds 1 --tag smoke --features 17 --common-scale --max-jets 2000 --out /tmp/smoke_frames.csv
  rm -f logs/ParticleTransformer/*/part_scratch_smoke_seed1_smoke*
  step "smoke done"
}

train10_std17()  { step "P0-a  ParT, published 17 features, 10M"; $SWEEP $TEN --models part --features 17 --tag std17; }
train10_mvoff()  { step "P0-b  LorentzParT, mis-fed embed_vector (no --cartesian-mv), 10M"
                   $SWEEP $TEN --models lorentzpart --tag mvoff; }
train10_aug()    { step "P1-a  ParT + boost augmentation, 10M"; $SWEEP $TEN --models part --boost-aug $AUG --tag aug; }

frames10_early() {   # the headline comparison as soon as P0-a is trained
  step "P2  10M frames: fixed models vs standard-feature ParT"
  frames $R/frames_10m_fixed_test.csv --scale 10m --seeds $SEEDS --tag fixed --common-scale --cartesian-mv
  frames $R/frames_10m_std17_test.csv --scale 10m --seeds $SEEDS --tag std17 --common-scale --features 17 --models part
}

eval10() {
  frames10_early
  step "P2  10M test-set evals"
  # 5M test jets (500k QCD) per 10M model: rejection to ~5-15% and about a quarter of the full-set time
  auc $R/eval_10m_fixed_test5M.csv --scale 10m --seeds $SEEDS --tag fixed --common-scale --cartesian-mv --max-jets 5000000
  auc $R/eval_10m_std17_test5M.csv --scale 10m --seeds $SEEDS --tag std17 --common-scale --features 17 --models part --max-jets 5000000
  auc $R/eval_10m_mvoff_test5M.csv --scale 10m --seeds $SEEDS --tag mvoff --common-scale --models lorentzpart --max-jets 5000000
  auc $R/eval_10m_aug_test5M.csv   --scale 10m --seeds $SEEDS --tag aug   --common-scale --models part --max-jets 5000000
  frames $R/frames_10m_mvoff_test.csv --scale 10m --seeds $SEEDS --tag mvoff --common-scale --models lorentzpart
  frames $R/frames_10m_aug_test.csv   --scale 10m --seeds $SEEDS --tag aug   --common-scale --models part
}

# one 100M cell (model, seed) per stage, ~15 h each
HUNDRED="--train-dir $TRAIN100 --scale 100m --steps-per-epoch 20000 --num-epochs 30 --cartesian-mv --tag fixed"
train100() { step "P1-b  100M $1 scratch, seed $2"; $SWEEP $HUNDRED --models $1 --seeds $2; }
train100_part_s123() { train100 part 123; }
train100_part_s456() { train100 part 456; }
train100_lpt_s123()  { train100 lorentzpart 123; }
train100_lpt_s456()  { train100 lorentzpart 456; }

eval100() {
  step "P2  100M test-set evals (full 20M test set)"
  auc $R/eval_100m_fixed_test20M_3seeds.csv --scale 100m --seeds $SEEDS --tag fixed --common-scale --cartesian-mv --max-jets 20000000
  frames $R/frames_100m_fixed_test.csv --scale 100m --seeds $SEEDS --tag fixed --common-scale --cartesian-mv
}

# P3: architecture vs augmentation. Same settings as the un-augmented cells, plus --boost-aug.
train10_lptaug() { step "P3-a  LorentzParT + boost augmentation, 10M"
                   $SWEEP $TEN --models lorentzpart --cartesian-mv --boost-aug $AUG --tag aug; }
eval10_lptaug() {
  step "P3-a  10M test-set evals, LorentzParT + augmentation"
  frames $R/frames_10m_lptaug_test.csv --scale 10m --seeds $SEEDS --tag aug --common-scale --cartesian-mv --models lorentzpart
  auc $R/eval_10m_lptaug_test5M.csv    --scale 10m --seeds $SEEDS --tag aug --common-scale --cartesian-mv --models lorentzpart --max-jets 5000000
}
train100_aug() { step "P3-b  100M ParT + boost augmentation, seed $1"
                 $SWEEP --train-dir $TRAIN100 --scale 100m --steps-per-epoch 20000 --num-epochs 30 \
                     --models part --boost-aug $AUG --tag aug --seeds $1; }
train100_aug_s42()  { train100_aug 42; }
train100_aug_s123() { train100_aug 123; }
train100_aug_s456() { train100_aug 456; }
eval100_aug() {
  step "P3-b  100M test-set evals, ParT + augmentation"
  frames $R/frames_100m_aug_test.csv --scale 100m --seeds $SEEDS --tag aug --common-scale --models part
  auc $R/eval_100m_aug_test20M.csv   --scale 100m --seeds $SEEDS --tag aug --common-scale --models part --max-jets 20000000
}

STAGES=${*:-"train10_std17 frames10_early train10_mvoff train10_aug eval10 train100_part_s123 train100_part_s456 train100_lpt_s123 train100_lpt_s456 eval100 train10_lptaug eval10_lptaug train100_aug_s42 train100_aug_s123 train100_aug_s456 eval100_aug"}
for s in $STAGES; do
  declare -F "$s" > /dev/null || { echo "unknown stage: $s"; exit 2; }
done
for s in $STAGES; do
  "$s"
  [ $NFAIL -eq 0 ] || { echo "[STOP] $s had failures; later stages not run"; break; }
done
step "ALL DONE: $STAGES  ($NFAIL failed commands)"
exit $((NFAIL > 0))
