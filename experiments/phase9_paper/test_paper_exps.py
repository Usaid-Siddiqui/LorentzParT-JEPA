"""
Phase 9 tests — the code paths added for the paper's remaining experiments. CPU only, no data.

    python experiments/phase9_paper/test_paper_exps.py

Covers: the published-ParT 17-feature input (features, loader, model, eval == train), the
longitudinal-boost augmentation (same transform as eval_frames), and the new trainer flags.
"""
import contextlib
import io
import os
import sys

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(_HERE))
sys.path.insert(0, _REPO)
sys.path.insert(0, os.path.join(_REPO, "experiments", "phase7_scaling"))

from src.utils.data.jet_features import standard_features
from src.utils.data.streaming_jetclass import StreamingJetClassDataset
from src.models import ParticleTransformer
import train_phase7 as T7
import eval_frames as F

RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append((name, bool(cond)))
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  — {detail}" if detail else ""))


def synthetic_raw(n_jets=8, P=128, seed=0):
    """Raw (n, P, 14) jets: massless particles around a jet axis inside the JetClass acceptance."""
    rng = np.random.default_rng(seed)
    out = np.zeros((n_jets, P, 14), np.float32)
    for j in range(n_jets):
        n = rng.integers(10, 60)
        eta0, phi0 = rng.uniform(-1.8, 1.8), rng.uniform(-np.pi, np.pi)
        w = rng.random(n); w /= w.sum()
        pT = w * rng.uniform(550, 950)
        eta = eta0 + 0.15 * rng.standard_normal(n)
        phi = np.remainder(phi0 + 0.15 * rng.standard_normal(n) + np.pi, 2 * np.pi) - np.pi
        out[j, :n, 0], out[j, :n, 1], out[j, :n, 2] = pT, eta, phi
        out[j, :n, 3] = pT * np.cosh(eta)
        out[j, :n, 4:8] = 0.05 * rng.standard_normal((n, 4))
        out[j, :n, 8] = rng.choice([-1, 0, 1], n)
        out[j, np.arange(n), 9 + rng.integers(0, 5, n)] = 1.0   # one PID flag per particle
    return out


def fake_reader(raw, labels):
    def read(path, feats, P, chunk):
        X = np.transpose(raw, (0, 2, 1)).copy()              # reader yields (n, F, P)
        yield X, labels
    return read


def test_standard_features():
    raw = synthetic_raw()
    f = standard_features(raw)
    valid = raw[..., 3] > 0
    check("17 features, padding exactly zero", f.shape == raw.shape[:2] + (17,) and
          np.all(f[~valid] == 0) and np.isfinite(f).all())
    # Hand-computed reference for one particle of one jet
    j = raw[0]; v = j[:, 3] > 0
    px, py, pz = (j[v, 0] * np.cos(j[v, 2])).sum(), (j[v, 0] * np.sin(j[v, 2])).sum(), \
                 (j[v, 0] * np.sinh(j[v, 1])).sum()
    jpt, jeta, jphi, jE = np.hypot(px, py), np.arcsinh(pz / np.hypot(px, py)), np.arctan2(py, px), j[v, 3].sum()
    deta, dphi = j[0, 1] - jeta, np.remainder(j[0, 2] - jphi + np.pi, 2 * np.pi) - np.pi
    ref = [(np.log(j[0, 0]) - 1.7) * 0.7, (np.log(j[0, 3]) - 2.0) * 0.7,
           (np.log(j[0, 0] / jpt) + 4.7) * 0.7, (np.log(j[0, 3] / jE) + 4.7) * 0.7,
           (np.hypot(deta, dphi) - 0.2) * 4.0]
    ref = np.clip(ref, -5, 5).tolist() + list(j[0, 8:14]) + [np.tanh(j[0, 4]), np.clip(j[0, 5], 0, 1),
                                                           np.tanh(j[0, 6]), np.clip(j[0, 7], 0, 1), deta, dphi]
    check("matches hand computation", np.allclose(f[0, 0], ref, atol=1e-4),
          f"max err {np.abs(f[0, 0] - np.array(ref)).max():.1e}")
    # Longitudinal boost (massless particles): pT, dphi, PID, displacement are exactly invariant; the
    # energy features move a lot; deta (and dR) move slightly, because the MASSIVE jet's
    # pseudorapidity does not shift by exactly y — true of published ParT's features too.
    t = torch.from_numpy(raw.astype(np.float64)); valid_t = t[..., 3] > 0
    Pb = F.boost_z(F.to_cart(t[..., :4]), 1.5)
    rb = t.clone(); rb[..., :4] = F.to_coords(Pb); rb[~valid_t] = 0
    fb = standard_features(rb.numpy())
    moved = np.abs(fb - f)[valid].max(0)
    inv = [i for i in range(17) if i not in (1, 3, 4, 15)]
    check("z-boost: pT/dphi/PID/displacement invariant, energy features move, deta moves slightly",
          moved[inv].max() < 1e-4 and moved[[1, 3]].min() > 0.1 and 1e-3 < moved[15] < 0.05,
          f"invariant cols {moved[inv].max():.1e}, energy cols {moved[[1, 3]].round(2)}, deta {moved[15]:.3f}")


def test_boost_aug_matches_eval_transform():
    raw = synthetic_raw(1)[0]
    a = raw.copy(); StreamingJetClassDataset._boost_z(a, 0.8)
    t = torch.from_numpy(raw.astype(np.float64)); v = t[:, 3] > 0
    b = F.to_coords(F.boost_z(F.to_cart(t[:, :4]), 0.8)); b[~v] = 0
    check("training augmentation == eval_frames boost_z",
          np.allclose(a[:, :4], b.numpy(), atol=1e-3) and np.all(a[~v.numpy()] == 0),
          f"max diff {np.abs(a[:, :4] - b.numpy()).max():.1e}")
    m0 = F.jet_kinematics(F.to_cart(t[None, :, :4]), v[None])[2]
    m1 = F.jet_kinematics(F.to_cart(torch.from_numpy(a[None, :, :4].astype(np.float64))), v[None])[2]
    check("augmented jet keeps its mass", abs(float(m1 / m0) - 1) < 1e-4)


def test_loader():
    raw = synthetic_raw(16); y = np.eye(10, dtype=np.float32)[np.arange(16) % 10]
    kw = dict(particle_features=T7.FEATURES[17], norm_dict=T7.NORM_DICT_COMMON, normalize=T7.NORMALIZE,
              shuffle_buffer=1, chunk_reader=fake_reader(raw, y))
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        open(os.path.join(d, 'X_0.root'), 'w').close()
        std = [x for x, _ in StreamingJetClassDataset(d, standard_features=True, **kw)]
        base = [x for x, _ in StreamingJetClassDataset(d, **kw)]
        aug1 = [x for x, _ in StreamingJetClassDataset(d, boost_aug=2.0, seed=1, **kw)]
        aug2 = [x for x, _ in StreamingJetClassDataset(d, boost_aug=2.0, seed=2, **kw)]
    check("17-feature loader emits 4 + 17 columns", std[0].shape == (128, 21))
    check("17-feature loader keeps the normalised 4-vector first",
          all(torch.equal(a[:, :4], b[:, :4]) for a, b in zip(std, base)))
    shift = [float((a[:, 1] - b[:, 1])[b[:, 3] > 0].mean()) for a, b in zip(aug1, base)]
    check("augmentation shifts eta by a per-jet random amount within (-2, 2)",
          np.std(shift) > 0.3 and max(map(abs, shift)) < 2.2 and
          any(not torch.equal(a, b) for a, b in zip(aug1, aug2)),
          f"per-jet shifts {np.round(shift[:4], 2)}")
    check("augmentation leaves pT and phi alone",
          all(torch.allclose(a[:, [0, 2]], b[:, [0, 2]]) for a, b in zip(aug1, base)))
    try:
        StreamingJetClassDataset('.', particle_features=T7.FEATURES[14], norm_dict=T7.NORM_DICT,
                                 mask_mode='biased', boost_aug=1.0, chunk_reader=fake_reader(raw, y))
        ok = False
    except (ValueError, FileNotFoundError) as e:
        ok = isinstance(e, ValueError) or 'root' in str(e)
    check("augmentation refused for SSL masking", ok)


def test_eval_equals_train():
    """eval_frames' model_input (untransformed) must reproduce the loader's 17-feature tensor."""
    raw = synthetic_raw(4); y = np.eye(10, dtype=np.float32)[:4]
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        open(os.path.join(d, 'X_0.root'), 'w').close()
        ds = StreamingJetClassDataset(d, particle_features=T7.FEATURES[17], norm_dict=T7.NORM_DICT_COMMON,
                                      normalize=T7.NORMALIZE, shuffle_buffer=1, standard_features=True,
                                      chunk_reader=fake_reader(raw, y))
        train = torch.stack([x for x, _ in ds])
    t = torch.from_numpy(raw.astype(np.float64)); v = t[..., 3] > 0
    ev = F.model_input(t, F.to_cart(t[..., :4]), v, T7.NORM_DICT_COMMON, standard=True)
    check("eval_frames input == training input (17 features)", torch.allclose(ev, train, atol=1e-4),
          f"max diff {(ev - train).abs().max():.1e}")


def test_model():
    m = ParticleTransformer(**T7.ARCH, num_cls_layers=2, num_classes=10, ragged_pair_embed=True,
                            num_extra_features=17, embed_four_vector=False)
    x = torch.from_numpy(np.concatenate([synthetic_raw(2)[..., :4], standard_features(synthetic_raw(2))], -1))
    x[..., 0] /= 92.7; x[..., 3] /= 92.7
    out = m(x)
    check("17-feature ParT: proj takes 17 inputs, forward/backward work",
          m.encoder.proj.in_features == 17 and out.shape == (2, 10) and
          (out.sum().backward() or m.encoder.proj.weight.grad is not None))
    p14 = sum(p.numel() for p in ParticleTransformer(**T7.ARCH, num_cls_layers=2, num_classes=10,
                                                      ragged_pair_embed=True, num_extra_features=10).parameters())
    p17 = sum(p.numel() for p in m.parameters())
    check("parameter count within 0.1% of the 14-feature ParT", abs(p17 - p14) / p14 < 1e-3,
          f"{p17} vs {p14}")


def test_trainer_flags():
    def parse(argv):
        sys.argv = ['train_phase7.py', '--train-dir', 'x', '--val-dir', 'x', '--config', 'x',
                    '--run-name', 'r'] + argv
        with contextlib.redirect_stderr(io.StringIO()):
            try:
                return T7.parse_args()
            except SystemExit:
                return None
    a = parse(['--model', 'part', '--protocol', 'scratch', '--features', '17', '--boost-aug', '2'])
    check("--features 17 / --boost-aug accepted for part scratch", a is not None)
    check("--features 17 refused for lorentzpart",
          parse(['--model', 'lorentzpart', '--protocol', 'scratch', '--features', '17']) is None)
    check("--boost-aug refused for JEPA pretraining",
          parse(['--model', 'part', '--protocol', 'jepa_pretrain', '--boost-aug', '1']) is None)
    tcfg = type('C', (), dict(num_epochs=4, steps_per_epoch=10))
    b = parse(['--model', 'part', '--protocol', 'scratch'])
    check("run metadata unchanged when the new flags are off (old checkpoints still resume)",
          'boost_aug' not in T7.run_meta(b, tcfg) and T7.run_meta(a, tcfg)['boost_aug'] == 2.0)
    check("n_extra: 14 -> 10, 17 -> 17", T7.n_extra_for(14) == 10 and T7.n_extra_for(17) == 17)


def main():
    torch.manual_seed(0)
    for name, fn in [("standard features", test_standard_features),
                     ("boost augmentation", test_boost_aug_matches_eval_transform),
                     ("loader", test_loader), ("eval == train", test_eval_equals_train),
                     ("model", test_model), ("trainer flags", test_trainer_flags)]:
        print(f"\n{name}")
        fn()
    n_ok = sum(ok for _, ok in RESULTS)
    print(f"\n{n_ok}/{len(RESULTS)} passed")
    sys.exit(0 if n_ok == len(RESULTS) else 1)


if __name__ == '__main__':
    main()
