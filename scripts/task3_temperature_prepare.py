"""Task 3 under temperature change, step 1: windows, identity checks and residuals.

Data: the OGW CFRP temperature dataset (fetch_ogw_temperature.py; same plate, network
and 40 kHz excitation as OGW-1). Sessions in recording order: udam-1 and udam-2 (undamaged),
then one cycle each with the reversible defect at D12, D16, D04 and D24; every cycle steps
the chamber 20.5 -> 60 -> 20.5 degC (161 measurements).

Preprocessing, as for Task 3 (prepare_ogw1.py): the files were reduced from 10 MHz to 1 MHz
with the same filter (gwtsfm.ogw.decimate), the 36 crossing paths are kept in the same order,
and each signal is cut to a 512-sample window from the excitation onset. The onset follows
gwtsfm.ogw.read_h5 (first sample where the recorded excitation exceeds 1% of its peak,
median over the files of a session). It is taken from the reference session, udam, and used
for every session: in the D04, D16 and D24 files the noise floor of the excitation record
(0.5-1.2% of its peak) crosses the 1% threshold before the burst, so their stored onsets are
about 4 samples too early, while the received signals of all sessions are aligned to within
a fraction of a sample (lag check below). A window per session would shift the damaged
sessions against the references.

Identity checks against OGW-1 (results/task3_temperature/identity.json); the script stops
if one fails:
  * the 36 paths, transducer positions and defect positions (D04, D12, D16, D24) equal those
    of data/ogw1/residuals.npz, and the zones follow gwtsfm.ogw.zone_of (1, 3, 4, 6)
  * sampling rate 1 MHz and window start equal to OGW-1's at 40 kHz
  * udam-1 signals recorded within 0.5 degC of OGW-1's mean baseline temperature T0
    correlate with OGW-1's mean 40 kHz baseline of the same path (median correlation,
    lag and amplitude ratio are reported; the check fails below a median of 0.95 or above
    a median lag of 0.5 samples)
  * lag of every session against udam-1 at the nearest temperature

Residuals. Healthy references come from udam-1 on a temperature grid with spacing
s in {0.5, 2, 5, 10} degC: for each grid point, the nearest measurement of the heating half
and of the cooling half (as in E1, ext_temperature.reference_set). The tests are udam-2 (the
healthy control) and the four damaged sessions, 805 measurements. For a test x and path p the
baseline b_p is chosen by
  OBS       the reference with the smallest residual energy on that path (optimal
            baseline selection)
  OBS+BSS   the three references nearest in temperature, each stretched in time by every
            factor in 0.96-1.04 (baseline signal stretch), the best one per path (as in E1)
  none      the mean of the references (no temperature compensation; control)
and the residual is r_p = x_p - b_p. Drift residuals, the healthy normaliser: every
reference is treated leave-one-out, with the same compensation from the other references.
Stretching uses 560 samples from the onset, so that the stretched 512-sample window is never
padded.

Output: data/ogw_temp/task3t_inputs.npz
    R__<variant>__<s>  (805, 36, 512)  test residuals, scaled as the OGW-1 damage residuals
    D__<variant>__<s>  (n_s, 36, 512)  drift residuals, scaled as the OGW-1 drift residuals
    session, temp, stamp (805,), refs__<s>, ref_temp__<s>, cross, tpos, dpos, T0, onset
The two scales are those that scripts/embed.py applied to OGW-1 (the standard deviation of
the residual array R and of the drift array B in residuals.npz), so the embeddings are made
exactly as for the maps the Task 3 localiser is trained on.

    python scripts/task3_temperature_prepare.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gwtsfm.config import DATA, RESULTS  # noqa: E402
from gwtsfm.ogw import CROSS_PATHS, DAMAGE_XY, PAIRS, TRANSDUCER_XY, zone_of  # noqa: E402
from ext_temperature import ALPHAS, reference_set, residual_energy  # noqa: E402

RAW = DATA / "ogw_temp"
OUT = RAW / "task3t_inputs.npz"
SPACINGS = [0.5, 2, 5, 10]
VARIANTS = ["OBS", "OBS+BSS", "none"]
DAMAGED = ["D04", "D12", "D16", "D24"]
L, L_STRETCH = 512, 560


# ------------------------------------------------------------------------------ data
def sessions():
    """Signals (n, 66, N), temperature, stamp and session name, in recording order."""
    parts = []
    z = np.load(RAW / "ogwT_f40kHz_udam.npz")
    order = np.argsort(z["stamp"])
    half = len(order) // 2                                    # two temperature cycles
    onset = float(z["onset"])
    for name, idx in [("udam-1", order[:half]), ("udam-2", order[half:])]:
        parts.append((name, z["X"][idx], z["temp"][idx], z["stamp"][idx], float(z["fs"])))
    stored = {"udam": onset}
    for plate in DAMAGED:
        z = np.load(RAW / f"ogwT_f40kHz_{plate}.npz")
        order = np.argsort(z["stamp"])
        parts.append((plate, z["X"][order], z["temp"][order], z["stamp"][order], float(z["fs"])))
        stored[plate] = float(z["onset"])
    parts.sort(key=lambda p: p[3][0])                         # sessions in recording order
    return parts, onset, stored


def lag(a, b, max_lag=50):
    """Sub-sample lag of a against b, per row (cross-correlation peak, parabolic fit)."""
    n = 2 * a.shape[-1]
    cc = np.fft.irfft(np.fft.rfft(a, n) * np.conj(np.fft.rfft(b, n)), n)
    cc = np.concatenate([cc[..., -max_lag:], cc[..., :max_lag + 1]], -1)
    k = cc.argmax(-1)
    take = lambda j: np.take_along_axis(cc, np.clip(j, 0, 2 * max_lag)[..., None], -1)[..., 0]  # noqa: E731
    y0, y1, y2 = take(k - 1), take(k), take(k + 1)
    return k - max_lag + 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2 + 1e-12)


def corr(a, b):
    """Pearson correlation of a and b along the last axis."""
    a = a - a.mean(-1, keepdims=True)
    b = b - b.mean(-1, keepdims=True)
    return (a * b).sum(-1) / np.sqrt((a * a).sum(-1) * (b * b).sum(-1))


# ------------------------------------------------------------------------------ compensation
def stretched(b):
    """b (P, L_STRETCH) stretched by every factor in ALPHAS, cut to L: (A, P, L)."""
    n = b.shape[-1]
    pos = np.clip(np.arange(L)[None] / ALPHAS[:, None], 0, n - 1)
    i0 = np.floor(pos).astype(int)
    i1 = np.minimum(i0 + 1, n - 1)
    w = (pos - i0)[:, None, :]
    return b[:, i0].transpose(1, 0, 2) * (1 - w) + b[:, i1].transpose(1, 0, 2) * w


def baseline(variant, x, temp_x, Xr, Xr_long, temp_r):
    """Compensated baseline (P, L) of measurement x (P, L) from references Xr (n, P, L)."""
    if variant == "none":
        return Xr.mean(0)
    if variant == "OBS":
        best = residual_energy(x[None], Xr).argmin(0)           # (P,) best reference per path
        return Xr[best, np.arange(x.shape[0])]
    # OBS+BSS: the three nearest references in temperature, every stretch factor
    near = np.argsort(np.abs(temp_r - temp_x), kind="stable")[:3]
    cand = np.concatenate([stretched(Xr_long[i]) for i in near])  # (3 * A, P, L)
    best = residual_energy(x[None], cand).argmin(0)
    return cand[best, np.arange(x.shape[0])]


def residuals(variant, X, X_long, temp, refs, tests):
    """Test residuals (len(tests), P, L) and leave-one-out drift residuals (len(refs), P, L)."""
    R = np.stack([X[t] - baseline(variant, X[t], temp[t], X[refs], X_long[refs], temp[refs]) for t in tests])
    D = []
    for i in refs:
        o = refs[refs != i]
        D.append(X[i] - baseline(variant, X[i], temp[i], X[o], X_long[o], temp[o]))
    return R, np.stack(D)


# ------------------------------------------------------------------------------ main
def main():
    """Run the identity checks, then write the residuals for every spacing and variant."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    res_dir = RESULTS / "task3_temperature"
    res_dir.mkdir(parents=True, exist_ok=True)

    # the temperature sessions, OGW-1 at 40 kHz, and the OGW-1 residuals (for checks and scaling)
    parts, onset_ref, stored = sessions()
    o1 = np.load(DATA / "ogw1" / "ogw1_f40kHz.npz")
    ref = np.load(DATA / "ogw1" / "residuals.npz")
    start = int(round(onset_ref))
    checks, ok = {}, {}

    # sampling rate, window, paths, coordinates, zones
    checks["fs_hz"] = {"ogw1": float(o1["fs"]), **{p[0]: p[4] for p in parts}}
    ok["fs"] = all(abs(v - 1e6) < 1 for v in checks["fs_hz"].values())
    checks["onset_samples"] = {"ogw1_40kHz": float(o1["onset"]), **{f"stored_{k}": v for k, v in stored.items()},
                               "window_start_used": start}
    ok["window_start"] = start == int(round(float(o1["onset"])))
    cross = np.array([PAIRS[c] for c in CROSS_PATHS])
    tpos = np.array([TRANSDUCER_XY[k] for k in range(1, 13)])
    dpos = np.array([DAMAGE_XY[int(d[1:])] for d in DAMAGED])
    ok["paths"] = bool(np.array_equal(cross, ref["cross"]))
    ok["transducers"] = bool(np.array_equal(tpos, ref["tpos"]))
    ok["defects"] = bool(np.array_equal(dpos, ref["dpos"][[int(d[1:]) - 1 for d in DAMAGED]]))
    checks["zones"] = {d: zone_of(int(d[1:])) for d in DAMAGED}
    ok["zones"] = checks["zones"] == {"D04": 1, "D12": 3, "D16": 4, "D24": 6}
    checks["defect_xy_mm"] = {d: list(map(int, xy)) for d, xy in zip(DAMAGED, dpos)}

    # signals: 36 crossing paths, window from the onset (560 samples kept for stretching)
    X_long = np.concatenate([p[1][:, CROSS_PATHS, start:start + L_STRETCH] for p in parts]).astype(np.float64)
    X = X_long[..., :L]
    temp = np.concatenate([p[2] for p in parts])
    stamp = np.concatenate([p[3] for p in parts])
    session = np.concatenate([[p[0]] * len(p[1]) for p in parts])

    # OGW-1 baseline temperature and agreement of the two datasets near it
    names = o1["name"]
    is_b = np.array([n.startswith("baseline") for n in names])
    T0 = float(o1["temp"][is_b].mean())
    B1 = o1["X"][is_b][:, CROSS_PATHS, start:start + L].astype(np.float64).mean(0)   # (36, L)
    near = np.flatnonzero((session == "udam-1") & (np.abs(temp - T0) <= 0.5))
    c = corr(X[near], B1[None])
    lg = lag(X[near], np.broadcast_to(B1, X[near].shape))
    amp = np.sqrt((X[near] ** 2).mean(-1)) / np.sqrt((B1 ** 2).mean(-1))[None]
    checks["T0_degC"] = T0
    checks["T0_range_degC"] = [float(o1["temp"][is_b].min()), float(o1["temp"][is_b].max())]
    checks["udam1_near_T0"] = {"n_measurements": int(len(near)), "temps": [float(t) for t in temp[near]],
                               "corr_median": float(np.median(c)), "corr_p05": float(np.percentile(c, 5)),
                               "corr_min": float(c.min()), "lag_median_samples": float(np.median(lg)),
                               "lag_iqr": float(np.subtract(*np.percentile(lg, [75, 25]))),
                               "rms_ratio_median": float(np.median(amp))}
    ok["agreement_with_ogw1"] = bool(np.median(c) >= 0.95 and abs(np.median(lg)) <= 0.5)

    # lag of every session against udam-1 at the nearest temperature
    pool = np.flatnonzero(session == "udam-1")
    lags = {}
    for s in dict.fromkeys(session):
        if s == "udam-1":
            continue
        idx = np.flatnonzero(session == s)
        r = pool[np.abs(temp[pool][None] - temp[idx][:, None]).argmin(1)]
        v = lag(X[idx], X[r])
        lags[s] = {"median": float(np.median(v)), "iqr": float(np.subtract(*np.percentile(v, [75, 25])))}
    checks["lag_vs_udam1_samples"] = lags
    ok["sessions_aligned"] = all(abs(v["median"]) <= 0.5 for v in lags.values())

    checks["ok"] = ok
    (res_dir / "identity.json").write_text(json.dumps(checks, indent=2))
    print(json.dumps(checks, indent=2))
    if not all(ok.values()):
        sys.exit(f"identity check failed: {[k for k, v in ok.items() if not v]}")

    # residuals for every spacing and compensation variant
    # udam-1 supplies the references; every other measurement is a test
    tests = np.flatnonzero(session != "udam-1")
    scale_R, scale_B = float(ref["R"].std()), float(ref["B"].std())   # as scripts/embed.py for OGW-1
    out = dict(session=session[tests], temp=temp[tests], stamp=stamp[tests], cross=cross, tpos=tpos,
               dpos=dpos, damaged=np.array(DAMAGED), T0=T0, onset=start, scale_R=scale_R, scale_B=scale_B,
               spacings=np.array(SPACINGS), variants=np.array(VARIANTS))
    for s in SPACINGS:
        refs, _ = reference_set(temp, pool, s)
        out[f"refs__{s:g}"], out[f"ref_temp__{s:g}"] = refs, temp[refs]
        for v in VARIANTS:
            R, D = residuals(v, X, X_long, temp, refs, tests)
            out[f"R__{v}__{s:g}"] = (R / scale_R).astype(np.float32)
            out[f"D__{v}__{s:g}"] = (D / scale_B).astype(np.float32)
            print(f"s = {s:g} degC, {v}: {len(refs)} references; rms residual / drift = "
                  f"{np.sqrt((R ** 2).mean()) / np.sqrt((D ** 2).mean()):.2f}", flush=True)
    np.savez(args.out, **out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
