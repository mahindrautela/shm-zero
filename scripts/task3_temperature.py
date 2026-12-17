"""Task 3 under temperature change, step 3: damage-index maps, zone, RAPID.

Question: the Task 3 localiser is trained on OGW-1, recorded at constant temperature. Does it
still put the damage in the right zone when the plate is measured between 20 and 60 degC and
the damage-index map is built with temperature compensation? How dense must the healthy
references be?

Inputs: data/ogw_temp/task3t_inputs.npz (task3_temperature_prepare.py), the embeddings of
task3_temperature_embed.py, and the OGW-1 40 kHz maps of Task 3 (results/task3_ogw1/di_maps.npz).

Damage-index maps, for every reference spacing s and compensation variant (OBS, OBS+BSS,
none), as in Task 3 (Eq. 2 of the paper; task3_ogw1_network.py):
  embedding  DI_p = |e(r_p) - m_p| / mean_i |e(d_ip) - m_p|, where e is the frozen embedding
             standardised with the mean and std of all drift-residual embeddings (healthy
             data only), d_ip the n drift residuals of path p and m_p their mean embedding
  physics    DI_p = mean(r_p^2) / mean_i mean(d_ip^2) (residual energy)
The map of a measurement is log DI over the 36 paths.

Localiser: logistic regression (C = 0.1) on the 28 OGW-1 40 kHz log-DI maps of the same
method, as in Task 3; it never sees temperature data.
  (a) "all 28"                trained on every OGW-1 position
  (b) "leave position out"    for the test session Dk, trained on the other 27 positions
      (the headline: the position itself was never seen in training)
RAPID (training-free, Task 3's settings): the median distance between the image maximum and
the defect, and the zone whose centre is nearest the maximum.

Test set: the 4 x 161 measurements of the damaged sessions at every spacing. Controls:
  * detection: AUC of the map magnitude (mean log DI) of the damaged maps against the 161
    maps of udam-2, the second healthy session
  * chance: the share of udam-2 maps that each classifier assigns to the zone of its test
    position. A classifier forced to pick a zone reaches this on maps with no damage at all.

Intervals: Clopper-Pearson 95% over the maps, which treats 161 measurements of one session
as independent; and a bootstrap over the four positions, the real independent unit.

Outputs in results/task3_temperature/:
    summary.csv       per method, variant, spacing, training: accuracy and intervals, chance
                      level, RAPID accuracy and error, detection AUC
    per_position.csv  the same per damage position, with the Spearman correlation of the DI
                      with path proximity
    by_gap.csv        accuracy against |T - nearest reference| and against |T - T0|
    maps.npz          log-DI maps (method, variant, spacing) -> (805, 36)

    python scripts/task3_temperature.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta, spearmanr
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gwtsfm import heads  # noqa: E402
from gwtsfm.config import DATA, EMBEDDINGS, PAPER_MODELS, RESULTS, SEED  # noqa: E402
from gwtsfm.ogw import path_distance, zone_of  # noqa: E402
import task3_ogw1_network as t3  # noqa: E402

PHYSICS = t3.PHYSICS
GAP_BINS = [0, 0.5, 1, 2.5, 5]
T0_BINS = [0, 5, 10, 20, 40]
TRAININGS = ["leave position out", "all 28"]
B = 2000


# ------------------------------------------------------------------------------ maps
def di_physics(R, D):
    """R (n, P, L) residuals, D (m, P, L) drift residuals (unscaled) -> DI (n, P)."""
    return (R ** 2).mean(-1) / (D ** 2).mean(-1).mean(0)[None]


def di_embedding(ER, ED):
    """ER (n, P, d) residual embeddings, ED (m, P, d) drift embeddings -> DI (n, P), Eq. 2."""
    ER, ED = t3.standardise(ED, ER, ED)
    m = ED.mean(0)                                              # (P, d)
    spread = np.linalg.norm(ED - m, axis=-1).mean(0)            # (P,)
    return np.linalg.norm(ER - m, axis=-1) / spread


def rapid_weights(cross, tpos, grid, beta=1.05):
    """(P, G) weight of every path at every grid point, as in task3_ogw1_network.rapid."""
    W = []
    for i, j in cross:
        a, b = tpos[i - 1], tpos[j - 1]
        r = (np.linalg.norm(grid - a, axis=1) + np.linalg.norm(grid - b, axis=1)) / np.linalg.norm(b - a)
        W.append(np.clip((beta - r) / (beta - 1), 0, None))
    return np.stack(W)


def rapid_xy(D, W, grid):
    """RAPID image maximum for every map: DI (n, P) -> (n, 2)."""
    return grid[(np.maximum(D - 1, 0) @ W).argmax(1)]


def clopper_pearson(k, n):
    """Exact 95% binomial interval for k correct out of n."""
    lo = beta.ppf(0.025, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
    return float(lo), float(hi)


# ------------------------------------------------------------------------------ main
def main():
    """Localise every damaged measurement with the OGW-1 localiser and write the result tables."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(RESULTS / "task3_temperature"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # inputs: compensated residuals (task3_temperature_prepare.py) and the OGW-1 training maps
    z = np.load(DATA / "ogw_temp" / "task3t_inputs.npz")
    session, temp, T0 = z["session"], z["temp"], float(z["T0"])
    spacings, variants, damaged = list(z["spacings"]), list(z["variants"]), list(z["damaged"])
    cross, tpos = z["cross"], z["tpos"].astype(float)
    ogw = np.load(DATA / "ogw1" / "residuals.npz")
    dpos_all = ogw["dpos"].astype(float)
    # centre of each zone (4 positions per zone): RAPID's predicted point -> nearest zone
    centres = np.array([dpos_all[4 * g:4 * g + 4].mean(0) for g in range(7)])
    zone_train = np.arange(28) // 4
    # OGW-1 damage-index maps written by task3_ogw1_network.py (constant temperature)
    train_maps = np.load(RESULTS / "task3_ogw1" / "di_maps.npz")
    # 5 mm grid over the 500 mm plate for the RAPID image
    gx, gy = np.meshgrid(np.arange(0, 501, 5), np.arange(0, 501, 5))
    grid = np.c_[gx.ravel(), gy.ravel()].astype(float)
    W = rapid_weights(cross, tpos, grid)
    # the second healthy cycle: the control
    healthy = session == "udam-2"
    position = {d: int(d[1:]) for d in damaged}

    # residual energy (physics) plus every model whose embeddings exist
    methods = {PHYSICS: None}
    for key, name in PAPER_MODELS.items():
        f = EMBEDDINGS / "task3t" / f"{key}.npz"
        if f.exists():
            methods[name] = f
    print("methods:", list(methods), flush=True)

    summary, per_pos, gaps, maps = [], [], [], {}
    rng = np.random.default_rng(SEED)
    # bootstrap over the four positions (the independent unit), not over measurements
    boot_idx = rng.integers(0, len(damaged), size=(B, len(damaged)))   # same resamples for every row
    for name, f in methods.items():
        E = np.load(f) if f is not None else None
        # train the localiser on OGW-1 only: once on all 28 positions, and once per test position without it
        F_train = t3.log_di(train_maps[name.replace(" ", "_")][0])     # (28, 36) OGW-1 at 40 kHz
        clf_all = heads.logistic_regression(C=0.1).fit(F_train, zone_train)
        clfs = {"all 28": {d: clf_all for d in damaged}, "leave position out": {}}
        for d in damaged:
            keep = np.arange(28) != position[d] - 1
            clfs["leave position out"][d] = heads.logistic_regression(C=0.1).fit(F_train[keep], zone_train[keep])
        # every reference spacing and compensation variant gives one set of maps
        for s in spacings:
            ref_temp = z[f"ref_temp__{s:g}"]
            gap = np.abs(temp[:, None] - ref_temp[None]).min(1)
            for v in variants:
                k = f"{v}__{s:g}"
                # damage index per path (Eq. 2 for embeddings, residual energy for physics)
                if E is None:
                    D = di_physics(z[f"R__{k}"].astype(np.float64) * float(z["scale_R"]),
                                   z[f"D__{k}"].astype(np.float64) * float(z["scale_B"]))
                else:
                    D = di_embedding(E[f"R__{k}"].astype(np.float32), E[f"D__{k}"].astype(np.float32))
                M = t3.log_di(D)                                          # (805, 36)
                maps[f"{name} | {v} | {s:g}"] = M.astype(np.float32)
                # map magnitude (for detection AUC) and RAPID's point estimate
                mag = M.mean(1)
                xy = rapid_xy(D, W, grid)
                rapid_zone = np.argmin(np.linalg.norm(xy[:, None] - centres[None], axis=-1), 1) + 1
                # zone accuracy per damaged position, with intervals and per-bin counts
                for training in TRAININGS:
                    correct, accs, chance = [], {}, {}
                    for d in damaged:
                        idx = np.flatnonzero(session == d)
                        pred = clfs[training][d].predict(M[idx]) + 1
                        c = pred == zone_of(position[d])
                        correct.append(c)
                        accs[d] = c.mean()
                        # control: how often healthy maps are put in this position's zone
                        chance[d] = float((clfs[training][d].predict(M[healthy]) + 1 == zone_of(position[d])).mean())
                        err = np.linalg.norm(xy[idx] - dpos_all[position[d] - 1], axis=1)
                        prox = -path_distance(cross, tpos, dpos_all[[position[d] - 1]])[0]
                        rho = np.mean([spearmanr(D[i], prox).statistic for i in idx])
                        lo, hi = clopper_pearson(int(c.sum()), len(c))
                        per_pos.append(dict(method=name, variant=v, spacing=s, training=training, position=d,
                                            zone=zone_of(position[d]), n=len(c), acc=c.mean(), ci_lo=lo, ci_hi=hi,
                                            chance=chance[d], rapid_acc=float((rapid_zone[idx] == zone_of(position[d])).mean()),
                                            rapid_median_mm=float(np.median(err)),
                                            auc_detection=roc_auc_score(np.r_[np.zeros(healthy.sum()), np.ones(len(idx))],
                                                                        np.r_[mag[healthy], mag[idx]]),
                                            spearman=float(rho)))
                        # accuracy against the gap to the nearest reference, and against the distance from OGW-1's temperature
                        for lab, val, bins in [("gap", gap[idx], GAP_BINS), ("T_minus_T0", np.abs(temp[idx] - T0), T0_BINS)]:
                            for b0, b1 in zip(bins[:-1], bins[1:]):
                                sel = (val >= b0) & (val < b1)
                                gaps.append(dict(method=name, variant=v, spacing=s, training=training, position=d,
                                                 axis=lab, lo=b0, hi=b1, n=int(sel.sum()), correct=int(c[sel].sum())))
                    # summary over the 644 damaged maps of this method, variant, spacing and training
                    allc = np.concatenate(correct)
                    lo, hi = clopper_pearson(int(allc.sum()), len(allc))
                    per = np.array([accs[d] for d in damaged])
                    boot = per[boot_idx].mean(1)
                    dmg = np.isin(session, damaged)
                    err_all = np.linalg.norm(xy[dmg] - dpos_all[[position[d] - 1 for d in session[dmg]]], axis=1)
                    summary.append(dict(method=name, variant=v, spacing=s, training=training, n=len(allc),
                                        acc=allc.mean(), ci_lo=lo, ci_hi=hi,
                                        boot_lo=float(np.percentile(boot, 2.5)), boot_hi=float(np.percentile(boot, 97.5)),
                                        positions_majority=int((per > 0.5).sum()),
                                        chance=float(np.mean([chance[d] for d in damaged])),
                                        rapid_acc=float(np.mean([(rapid_zone[session == d] == zone_of(position[d])).mean()
                                                                 for d in damaged])),
                                        rapid_median_mm=float(np.median(err_all)),
                                        auc_detection=roc_auc_score(np.r_[np.zeros(healthy.sum()), np.ones(dmg.sum())],
                                                                    np.r_[mag[healthy], mag[dmg]]),
                                        **{f"acc_{d}": accs[d] for d in damaged}))
        print(f"{name} done", flush=True)

    S = pd.DataFrame(summary)
    S.to_csv(out / "summary.csv", index=False)
    pd.DataFrame(per_pos).to_csv(out / "per_position.csv", index=False)
    G = pd.DataFrame(gaps).groupby(["method", "variant", "spacing", "training", "axis", "lo", "hi"])[["n", "correct"]] \
        .sum().reset_index()
    G["acc"] = G.correct / G.n.replace(0, np.nan)
    G.to_csv(out / "by_gap.csv", index=False)
    np.savez(out / "maps.npz", **maps)
    head = S[S.training == "leave position out"]
    print(head.pivot_table(index=["variant", "method"], columns="spacing", values="acc").round(2).to_string())


if __name__ == "__main__":
    main()
