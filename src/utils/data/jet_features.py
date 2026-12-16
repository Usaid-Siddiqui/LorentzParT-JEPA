"""
The 17 per-particle input features of the published ParT (Qu et al. 2022, JetClass_full.yaml),
computed from our raw 14 columns.

Our default ParT input is the ABSOLUTE 4-vector (pT, eta, phi, E) plus 10 extras. Published ParT
instead uses mostly JET-RELATIVE kinematics (deta, dphi, dR, pT and E relative to the jet), which are
nearly unchanged by a longitudinal boost. This is the baseline the paper's robustness claim must beat.

The jet axis is the sum of the jet's valid constituents (not the stored jet_* branches), so the same
function gives consistent features for boosted jets in eval_frames.py.

Input  raw (..., P, 14): pT, eta, phi, E, d0val, d0err, dzval, dzerr, charge, isChargedHadron,
                         isNeutralHadron, isPhoton, isElectron, isMuon — unnormalised, padding = 0.
Output (..., P, 17) float32 in ParT's order and standardisation ((x - centre) * scale, clipped to
[-5, 5]); padded particles are exactly 0.
"""

import numpy as np

# (centre, scale) from ParT's JetClass_full.yaml; None = used as is
_STD = {'pt_log': (1.7, 0.7), 'e_log': (2.0, 0.7), 'logptrel': (-4.7, 0.7),
        'logerel': (-4.7, 0.7), 'deltaR': (0.2, 4.0)}
NUM_STANDARD_FEATURES = 17


def _scale(x, name):
    c, s = _STD[name]
    return np.clip((x - c) * s, -5.0, 5.0)


def standard_features(raw: np.ndarray) -> np.ndarray:
    assert raw.shape[-1] == 14, f"expected the 14 raw columns, got {raw.shape[-1]}"
    raw = raw.astype(np.float64)
    pT, eta, phi, E = raw[..., 0], raw[..., 1], raw[..., 2], raw[..., 3]
    valid = E > 0
    safe = lambda a: np.where(valid, a, 1.0)           # keep log() finite on padding

    px, py, pz = pT * np.cos(phi), pT * np.sin(phi), pT * np.sinh(eta)
    jpx, jpy, jpz, jE = ((a * valid).sum(-1, keepdims=True) for a in (px, py, pz, E))
    jpt = np.hypot(jpx, jpy)
    jeta = np.arcsinh(jpz / np.maximum(jpt, 1e-12))
    jphi = np.arctan2(jpy, jpx)

    deta = eta - jeta
    dphi = np.remainder(phi - jphi + np.pi, 2 * np.pi) - np.pi
    out = np.stack([
        _scale(np.log(safe(pT)), 'pt_log'),
        _scale(np.log(safe(E)), 'e_log'),
        _scale(np.log(safe(pT) / np.maximum(jpt, 1e-12)), 'logptrel'),
        _scale(np.log(safe(E) / np.maximum(jE, 1e-12)), 'logerel'),
        _scale(np.hypot(deta, dphi), 'deltaR'),
        raw[..., 8], raw[..., 9], raw[..., 10], raw[..., 11], raw[..., 12], raw[..., 13],  # charge, PID
        np.tanh(raw[..., 4]), np.clip(raw[..., 5], 0.0, 1.0),                              # d0, d0err
        np.tanh(raw[..., 6]), np.clip(raw[..., 7], 0.0, 1.0),                              # dz, dzerr
        deta, dphi,
    ], axis=-1)
    out[~valid] = 0.0
    return out.astype(np.float32)
