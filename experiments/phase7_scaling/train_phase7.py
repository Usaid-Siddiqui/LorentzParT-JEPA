"""
Phase 7 training entry — one cell of the 2x2 {part, lorentzpart} x {scratch, jepa}, streaming JetClass.

torchrun-compatible (reads RANK/LOCAL_RANK/WORLD_SIZE from env → DDP), so the dual-GPU workflow is:
    torchrun --standalone --nproc_per_node=2 experiments/phase7_scaling/train_phase7.py \
        --model lorentzpart --protocol scratch \
        --train-dir /data/jetclass/train_100M --val-dir /data/jetclass/val_5M \
        --config experiments/phase7_scaling/configs/phase7_supervised.yaml \
        --run-name lorentzpart_scratch_100m_seed42 --seed 42

Protocols: scratch (supervised), jepa_pretrain (SSL), jepa_finetune (supervised from a JEPA encoder
via --weights). Encoder architecture is FIXED across all cells (parity); only the train recipe (yaml)
and the model/protocol vary. Features default to the full 14 (4-vector + 4 displacement + 6 PID).
"""

import argparse
import os
import sys

import torch
import yaml
from torch.distributed import init_process_group

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(_HERE))
sys.path.insert(0, _REPO)

from src.configs import TrainConfig
from src.engine import JetClassTrainer, JEPATrainer
from src.models import LorentzParT, ParticleTransformer, ParticleJEPA
from src.utils import set_seed, accuracy_metric_ce, cleanup_ddp
from src.utils.data.streaming_jetclass import StreamingJetClassDataset, KINEMATIC

DISPLACEMENT = ['part_d0val', 'part_d0err', 'part_dzval', 'part_dzerr']
PID = ['part_charge', 'part_isChargedHadron', 'part_isNeutralHadron',
       'part_isPhoton', 'part_isElectron', 'part_isMuon']
# 17 = published-ParT input: read the same raw 14 columns, the loader turns them into ParT's 17
# jet-relative features (src/utils/data/jet_features.py) and ParT embeds only those.
FEATURES = {4: KINEMATIC, 14: KINEMATIC + DISPLACEMENT + PID, 17: KINEMATIC + DISPLACEMENT + PID}


def n_extra_for(features):
    """Model input columns after the 4-vector."""
    return 17 if features == 17 else len(FEATURES[features]) - 4

NORM_DICT = {'pT': (92.72917175292969, 105.83937072753906),
             'eta': (0.0005733045982196927, 0.9174848794937134),
             'phi': (-0.00041169871110469103, 1.8136887550354004),
             'energy': (133.8745574951172, 167.528564453125)}
NORMALIZE = [True, False, False, True]

# Phase 8: pT and E must share ONE scale or m2 = E_sum^2 - |p_sum|^2 stops being the pair
# invariant mass — it goes negative for every in-cone pair and ln_m2 clamps to log(1e-8)
# (99.99% of real JetClass pairs, measured). Giving 'energy' the pT mean is the whole fix;
# the dataset just divides by these means, so no loader change is needed.
NORM_DICT_COMMON = {**NORM_DICT, 'energy': (NORM_DICT['pT'][0], NORM_DICT['energy'][1])}

# Shared encoder architecture — IDENTICAL for every cell so params match (parity is the whole point).
ARCH = dict(embed_dim=128, num_heads=8, num_layers=8)
# JEPA predictor/EMA — the corrected phase-2/6 recipe.
JEPA_EXTRA = dict(predictor_dim=64, predictor_heads=4, predictor_layers=4,
                  ema_momentum=0.999, use_attention_gate=True)


def init_ddp():
    if int(os.environ.get('WORLD_SIZE', 1)) > 1:
        local_rank = int(os.environ['LOCAL_RANK'])
        torch.cuda.set_device(local_rank)
        init_process_group('nccl')
        return local_rank, int(os.environ['WORLD_SIZE'])
    return 0, 1


def parse_args():
    p = argparse.ArgumentParser(description="Phase 7 — one 2x2 cell")
    p.add_argument('--model', required=True, choices=['part', 'lorentzpart'])
    p.add_argument('--protocol', required=True, choices=['scratch', 'jepa_pretrain', 'jepa_finetune'])
    p.add_argument('--train-dir', required=True)
    p.add_argument('--val-dir', required=True)
    p.add_argument('--config', required=True, help='train-recipe yaml (train: section)')
    p.add_argument('--run-name', required=True)
    p.add_argument('--features', type=int, default=14, choices=[4, 14, 17],
                   help='17 = published-ParT jet-relative features (part, scratch only)')
    p.add_argument('--weights', default=None, help='JEPA encoder checkpoint (jepa_finetune only)')
    p.add_argument('--num-classes', type=int, default=10)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--num-epochs', type=int, default=None, help='override config')
    p.add_argument('--steps-per-epoch', type=int, default=None, help='override config')
    p.add_argument('--common-scale', action='store_true',
                   help='Phase 8: scale pT and E by the same mean so ln_m2 is a real feature')
    p.add_argument('--cartesian-mv', action='store_true',
                   help='Phase 8: feed embed_vector (E,px,py,pz); lorentzpart only, needs --common-scale')
    p.add_argument('--bool-padding-mask', action='store_true',
                   help='Phase 8: exclude padded slots from attention (the float mask ADDED +1 to them)')
    p.add_argument('--boost-aug', type=float, default=0.0,
                   help='train-set augmentation: boost each jet along z by y ~ U(-a, a) (scratch only)')
    args = p.parse_args()
    if (args.features == 17 or args.boost_aug) and args.protocol != 'scratch':
        p.error('--features 17 and --boost-aug are for --protocol scratch')
    if args.features == 17 and args.model != 'part':
        p.error('--features 17 is the published-ParT input: --model part only')
    return args


def build_model(args, n_extra):
    encoder_type = 'part' if args.model == 'part' else 'lorentz'
    if args.protocol == 'jepa_pretrain':
        return ParticleJEPA(**ARCH, **JEPA_EXTRA, ragged_pair_embed=True,
                            num_extra_features=n_extra, encoder_type=encoder_type,
                            cartesian_mv=args.cartesian_mv, bool_padding_mask=args.bool_padding_mask)
    # supervised (scratch or jepa_finetune): classification model, optionally encoder-initialized
    cls = ParticleTransformer if args.model == 'part' else LorentzParT
    extra = {} if args.model == 'part' else dict(cartesian_mv=args.cartesian_mv)
    extra['bool_padding_mask'] = args.bool_padding_mask
    if args.features == 17:
        extra['embed_four_vector'] = False
    return cls(**ARCH, num_cls_layers=2, num_classes=args.num_classes,
               ragged_pair_embed=True, num_extra_features=n_extra, **extra,
               weights=args.weights if args.protocol == 'jepa_finetune' else None)


def run_meta(args, tcfg):
    """Everything that defines this run. Stored in each checkpoint and compared on resume."""
    meta = dict(model=args.model, protocol=args.protocol, features=args.features, seed=args.seed,
                common_scale=args.common_scale, cartesian_mv=args.cartesian_mv,
                num_epochs=tcfg.num_epochs, steps_per_epoch=tcfg.steps_per_epoch,
                weights=os.path.basename(args.weights) if args.weights else None)
    if args.boost_aug:
        meta['boost_aug'] = args.boost_aug        # only when ON, like bool_padding_mask below
    if args.bool_padding_mask:
        # recorded only when ON, so checkpoints written before this flag existed (float mask)
        # still match and can be resumed; an ON run can never resume an OFF checkpoint.
        meta['bool_padding_mask'] = True
    return meta


def maybe_resume(trainer, meta, rank):
    """Continue from this run's per-epoch checkpoint if one exists. Returns 'done' if the run
    already finished, 'resumed', or 'fresh'.

    A long sweep on a shared server gets killed (this one died 4 epochs into a 16 h stage when the
    Jupyter server restarted). Without this every kill costs the whole stage. Refuses to continue
    a checkpoint whose recorded config differs from the current one — resuming a different
    experiment under the same run name is exactly the silent failure this code base keeps hitting.
    """
    path = trainer.checkpoint_path
    if not path or not os.path.exists(path):
        return 'fresh'
    saved = torch.load(path, map_location='cpu', weights_only=False)
    saved_meta = saved.get('run_meta')
    if saved_meta != meta:
        diff = ({k: (saved_meta.get(k), v) for k, v in meta.items() if saved_meta.get(k) != v}
                if isinstance(saved_meta, dict) else 'checkpoint has no run metadata (written by older code)')
        raise SystemExit(
            f"[phase7] REFUSING to resume {trainer.run_name}: checkpoint config != current config.\n"
            f"         differences (saved, current): {diff}\n"
            f"         To start this cell over, delete its three files:\n"
            f"           {trainer.checkpoint_path}\n           {trainer.best_model_path}\n"
            f"           {trainer.logging_path}")
    if saved['epoch'] + 1 >= meta['num_epochs']:
        return 'done'
    del saved
    trainer.load_checkpoint(path)
    if rank == 0:
        print(f"[phase7] RESUMING {trainer.run_name} at epoch {trainer.start_epoch + 1}/"
              f"{meta['num_epochs']} (best val_loss so far {trainer.best_val_loss:.4f})", flush=True)
    return 'resumed'


def main():
    args = parse_args()
    set_seed(args.seed)
    torch.set_float32_matmul_precision('high')
    local_rank, world_size = init_ddp()
    device = torch.device(f'cuda:{local_rank}' if torch.cuda.is_available() else 'cpu')

    feats = FEATURES[args.features]
    n_extra = n_extra_for(args.features)
    is_jepa = args.protocol == 'jepa_pretrain'
    mask_mode = 'biased' if is_jepa else None

    ds_kw = dict(particle_features=feats,
                 norm_dict=NORM_DICT_COMMON if args.common_scale else NORM_DICT,
                 normalize=NORMALIZE, mask_mode=mask_mode, seed=args.seed,
                 standard_features=args.features == 17)
    train_ds = StreamingJetClassDataset(args.train_dir, boost_aug=args.boost_aug, **ds_kw)
    val_ds = StreamingJetClassDataset(args.val_dir, **ds_kw)

    with open(args.config) as f:
        tcfg = TrainConfig.from_dict(yaml.safe_load(f)['train'])
    if args.num_epochs is not None:
        tcfg.num_epochs = args.num_epochs
        # Keep the cosine schedule in step with the actual epoch count: the configs ship
        # T_max: 30 for their default 30 epochs, so overriding epochs (e.g. the 10M rung's 4)
        # without this left the LR barely annealed (0.000997 -> 0.000957 over 4 epochs).
        sch = getattr(tcfg, 'scheduler', None)
        if isinstance(sch, dict) and 'T_max' in sch:
            sch['T_max'] = args.num_epochs
    if args.steps_per_epoch is not None:
        tcfg.steps_per_epoch = args.steps_per_epoch

    model = build_model(args, n_extra).to(device)

    common = dict(model=model, train_dataset=train_ds, val_dataset=val_ds, device=device, config=tcfg)
    if is_jepa:
        trainer = JEPATrainer(**common, ema_momentum_start=0.999, ema_momentum_end=1.0)
    else:
        trainer = JetClassTrainer(**common, metric=accuracy_metric_ce)
    trainer._set_logging_paths(args.run_name)
    trainer.run_meta = run_meta(args, tcfg)
    state = maybe_resume(trainer, trainer.run_meta, local_rank)
    if state == 'done':
        if local_rank == 0:
            print(f"[phase7] {args.run_name} already complete — nothing to do.", flush=True)
        cleanup_ddp()
        return

    if local_rank == 0:
        print(f"[phase7] {args.run_name}: model={args.model} protocol={args.protocol} "
              f"features={args.features} (n_extra={n_extra}) common_scale={args.common_scale} "
              f"cartesian_mv={args.cartesian_mv} bool_padding_mask={args.bool_padding_mask} "
              f"boost_aug={args.boost_aug} "
              f"world_size={world_size} "
              f"steps/epoch={tcfg.steps_per_epoch} epochs={tcfg.num_epochs} "
              f"T_max={(tcfg.scheduler or {}).get('T_max')} amp={tcfg.amp}", flush=True)

    trainer.train()
    cleanup_ddp()
    if local_rank == 0:
        print(f"[phase7] done → {trainer.best_model_path}", flush=True)


if __name__ == '__main__':
    main()
