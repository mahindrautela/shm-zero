"""Fix, once and untimed, everything a monitoring system holds before a decision.

For every method of Tables 3, 4 and 5: the scale of the input signals, the healthy
reference statistics, the fitted head, a few test scans in their recorded form, and the
outputs the main pipeline gives for those scans. Everything is fitted with the code of the
main pipeline (scripts/ and gwtsfm/) on the data and embeddings it produced, and checked
against it; the timed runs (worker.py) then only apply what is stored here.

Which data, per table (fold 0 of each task's own cross-validation):
  Table 3  GW-TCW, grouped fold 0: heads trained on its training configurations, test scans
           = 8 healthy and 8 damaged held-out signals (1,000 samples at 2 MHz, as recorded)
  Table 4  NASA layup 2, cross-specimen setting with the first specimen held out: reference
           = healthy measurements of the other three, test scans = 4 healthy and 4 later
           measurements of the held-out specimen (252 signals x 2,000 samples, as recorded)
  Table 5  OGW-1, fold 0 (positions D1, D5, ..., D25 held out): references = the 20
           baselines of each phase, head trained on the other 21 positions, test scans = the
           10 MHz files of the 7 held-out positions at 40, 60 and 80 kHz, downloaded here

Output data/latency/table<N>/: common.npz (scales, references shared by all methods),
<method>.npz (head or reference statistics, and the expected outputs), scans, and for
Table 3 minirocket.pkl and cnn.pt.

    python latency/prepare.py                  # all three tables (skips what exists)
    python latency/prepare.py --tables 5 --redo
"""

from __future__ import annotations

import argparse
import io
import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from common import BUNDLE, NAMES, TABLES, TSFM, logistic_params, logistic_proba  # noqa: E402

sys.path.insert(0, str(common.ROOT / "scripts"))      # the task scripts of the main pipeline
from gwtsfm import baselines, heads  # noqa: E402
from gwtsfm.config import DATA, EMBEDDINGS, PAPER_MODELS, SEED  # noqa: E402

N_SCANS = 8          # test scans per table (Table 3: 16 single signals)


def check(name, got, want, atol):
    """Stop if a stored quantity does not reproduce the main pipeline's value."""
    err = float(np.max(np.abs(np.asarray(got, float) - np.asarray(want, float))))
    if not err <= atol:
        raise AssertionError(f"{name}: differs from the main pipeline by {err:.3g} (tolerance {atol:g})")
    return err


def save_logistic(path, model, F, **extra):
    """Store a fitted logistic-regression head, after checking the numpy re-implementation."""
    p = logistic_params(model)
    check(f"{path.name} head", logistic_proba(F, p), model.predict_proba(F), 1e-5)
    np.savez(path, **p, **extra)


# --------------------------------------------------------------------------- Table 3 (Task 1)
def table3(out, methods):
    """GW-TCW: scale, logistic heads (frozen models, |FFT|), MiniRocket and the 1D-CNN."""
    import task1_gwtcw as t1

    z = np.load(DATA / "gwtcw" / "gwtcw.npz")
    raw = np.concatenate([z["B"], z["D"]]).astype(np.float32)        # signals as recorded
    Xall, yall, cfgall = t1.load_gwtcw()                              # scaled as in the pipeline
    scale = raw.std()                                                 # the divisor load_gwtcw uses
    check("GW-TCW scale", raw / scale, Xall, 0)
    keep = t1.first_repeat(len(Xall))
    X, y, cfg = Xall[keep], yall[keep], cfgall[keep]
    tr, te = t1.grouped_folds(cfg)[0]
    sel = np.r_[te[y[te] == 0][:N_SCANS], te[y[te] == 1][:N_SCANS]]
    np.save(out / "scans.npy", raw[keep][sel])
    np.savez(out / "common.npz", scale=np.float32(scale), labels=y[sel], rows=np.flatnonzero(keep)[sel])
    feats, _ = t1.feature_sets(X, Xall, keep)

    for key in methods:
        if (out / f"{key}.npz").exists():
            continue
        if key in TSFM or key == "fft_lr":
            name = "|FFT| spectrum" if key == "fft_lr" else PAPER_MODELS[key]
            if name not in feats:
                print(f"  [skip] {key}: no embeddings in {EMBEDDINGS / 'gwtcw'}", flush=True)
                continue
            _, Fp, Fn = feats[name]
            m = t1.logistic().fit(np.r_[Fp[tr], Fn[tr]], np.r_[y[tr], y[tr]])   # sign-symmetric
            expected = 0.5 * (m.predict_proba(Fp[sel])[:, 1] + m.predict_proba(Fn[sel])[:, 1])
            check(f"{key} scores", expected, t1.damage_score(t1.logistic, Fp, Fn, y, tr, sel, True), 1e-12)
            save_logistic(out / f"{key}.npz", m, np.r_[Fp[sel], Fn[sel]], expected=expected)
        elif key == "minirocket":
            # baselines.minirocket_decision, split into fit (here) and decision (worker.py)
            from aeon.transformations.collection.convolution_based import MiniRocket
            from sklearn.linear_model import RidgeClassifierCV
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import StandardScaler
            Xtr, ytr = np.r_[X[tr], -X[tr]], np.r_[y[tr], y[tr]]
            rocket = MiniRocket(random_state=SEED).fit(Xtr[:, None, :])
            clf = make_pipeline(StandardScaler(), RidgeClassifierCV(alphas=np.logspace(-3, 3, 10)))
            clf.fit(rocket.transform(Xtr[:, None, :]), ytr)
            d = 0.5 * (clf.decision_function(rocket.transform(X[sel][:, None, :]))
                       + clf.decision_function(rocket.transform(-X[sel][:, None, :])))
            check("MiniRocket", d, baselines.minirocket_decision(X, y, tr, sel, sign_symmetric=True), 1e-9)
            with open(out / "minirocket.pkl", "wb") as fh:
                pickle.dump(dict(rocket=rocket, clf=clf), fh)
            np.savez(out / "minirocket.npz", expected=baselines.sigmoid(d))
        elif key == "cnn":
            # baselines.train_cnn as in task1_gwtcw.py (sign-symmetric, 40 epochs); the trained
            # network is kept by wrapping cnn_1d, which train_cnn calls to build it
            import torch
            built, cnn_1d = [], baselines.cnn_1d
            baselines.cnn_1d = lambda *a, **k: built.append(cnn_1d(*a, **k)) or built[-1]
            try:
                s = baselines.train_cnn(X, y, tr, sel, cfg, n_classes=2, epochs=40, sign_symmetric=True)
            finally:
                baselines.cnn_1d = cnn_1d
            torch.save(built[0].state_dict(), out / "cnn.pt")
            np.savez(out / "cnn.npz", expected=s, length=X.shape[1])
        print(f"  table 3: {NAMES[key]} ready", flush=True)


# --------------------------------------------------------------------------- Table 4 (Task 2)
def table4(out, methods):
    """NASA: scales and the same-path reference statistics of every detector."""
    import task2_nasa as t2

    f = DATA / "nasa" / "layup2.npz"
    if not f.exists():
        print(f"  [skip] table 4: {f} is missing (run scripts/prepare_nasa.py first)", flush=True)
        return False
    z = np.load(f)
    full = z["X"]                                                      # (62, 7, 36, 2000) as recorded
    specimen, cycles = z["specimen"], z["cycles"]
    healthy = cycles <= t2.HEALTHY_MAX_CYCLES
    plans = t2.evaluation_plans(specimen, healthy, 5, np.random.default_rng(0))
    _, _, held_out, ref, test = next(p for p in plans if p[0] == "cross-specimen")
    h, later = test[healthy[test]], test[~healthy[test]]
    later = later[np.argsort(np.abs(np.log(cycles[later]) - np.log(t2.DAMAGED_CYCLES)), kind="stable")]
    sel = np.r_[h[:N_SCANS // 2], later[:N_SCANS // 2]]               # includes the 20k measurement
    np.save(out / "scans.npy", full[sel])
    # input scales, computed exactly as the pipeline does
    emb_scale = full.reshape(-1, full.shape[-1])[:, :t2.L].std()      # scripts/embed.py, array_signals
    Xc = full[..., :t2.L].astype(np.float32)                           # task2_nasa.py, main
    feats = t2.feature_sets(Xc)                                        # raw / X.std(), |FFT|, embeddings
    check("NASA raw scale", Xc / Xc.std(), feats["Raw signal"][1], 0)
    np.savez(out / "common.npz", emb_scale=np.float32(emb_scale), raw_scale=np.float32(Xc.std()),
             length=t2.L, held_out=held_out, cycles=cycles[sel], rows=sel)

    for key in methods:
        if (out / f"{key}.npz").exists():
            continue
        if key in TSFM or key in ("raw", "fft"):
            name = {"raw": "Raw signal", "fft": "|FFT| spectrum"}.get(key, PAPER_MODELS.get(key))
            if name not in feats:
                print(f"  [skip] {key}: no embeddings in {EMBEDDINGS / 'nasa'}", flush=True)
                continue
            F = feats[name][1]
            Fr = F[ref]
            mu, sd = Fr.mean(0), Fr.reshape(-1, Fr.shape[-1]).std(0) + 1e-6   # as same_path_distance
            expected = t2.same_path_distance(F[ref], F[sel]).reshape(len(sel), -1).mean(1)
            check(f"{key} reference", np.sqrt((((F[sel] - mu) / sd) ** 2).mean(-1)).reshape(len(sel), -1).mean(1),
                  expected, 1e-5)
            np.savez(out / f"{key}.npz", mu=mu, sd=sd, expected=expected)
        else:                                  # baseline subtraction on the raw signal
            F = feats["Raw signal"][1]
            det = {"residual_energy": "baseline subtraction (residual energy)",
                   "one_minus_rho": "baseline subtraction (1 - correlation)"}[key]
            expected = t2.detector_scores("raw", F[ref], F[sel])[det].reshape(len(sel), -1).mean(1)
            np.savez(out / f"{key}.npz", mu=F[ref].mean(0), expected=expected)
        print(f"  table 4: {NAMES[key]} ready", flush=True)
    return True


# --------------------------------------------------------------------------- Table 5 (Task 3)
def table5(out, methods):
    """OGW-1: onsets, phase baselines, raw test scans, drift statistics and zone heads."""
    import fetch_ogw1
    import task3_ogw1_network as t3
    from gwtsfm.ogw import CROSS_PATHS, decimate, phase_of, read_h5

    z = np.load(DATA / "ogw1" / "residuals.npz")
    R, B, freqs = z["R"], z["B"], z["freqs"]
    zone = np.arange(28) // 4
    te = np.flatnonzero(np.arange(28) % 4 == 0)                       # fold 0 of leave-position-out
    tr = np.setdiff1d(np.arange(28), te)
    positions = te + 1

    if not (out / "common.npz").exists():
        # references fixed in advance, per frequency: excitation onset, and the mean of the 20
        # baselines of each phase on the crossing paths (as in scripts/prepare_ogw1.py)
        onsets, phase_means = [], []
        for fi, f in enumerate(freqs):
            zf = np.load(DATA / "ogw1" / f"ogw1_f{f}kHz.npz")
            X, names = zf["X"].astype(np.float32), list(zf["name"])
            onset = int(round(float(zf["onset"])))
            window = slice(onset, onset + R.shape[-1])
            is_base = np.array([n.startswith("baseline") for n in names])
            phase = np.array([(int(n.split("_")[1]) - 1) // 20 if b else -1 for n, b in zip(names, is_base)])
            pm = {p: np.mean([X[i] for i in range(len(names)) if is_base[i] and phase[i] == p], 0) for p in range(3)}
            for k in positions:
                i = names.index(f"D{k}")
                check(f"residual D{k} {f} kHz", (X[i] - pm[phase_of(k)])[CROSS_PATHS, window], R[fi, k - 1], 0)
            onsets.append(onset)
            phase_means.append(np.stack([pm[p][CROSS_PATHS, window] for p in range(3)]))

        # the test scans as recorded: one 10 MHz file per position and frequency
        (out / "scans").mkdir(exist_ok=True)
        folders = fetch_ogw1.list_folders()
        factors = []
        for fi, f in enumerate(freqs):
            for k in positions:
                folder = next(d for d in folders if d.endswith(f"_D{k}"))
                x, _, fs, _ = read_h5(io.BytesIO(fetch_ogw1.download(f"{folder}/pc_f{f}kHz.h5")), with_onset=True)
                np.save(out / "scans" / f"D{k:02d}_f{f}.npy", x)
            q = max(1, int(round((fs or 10e6) / 1e6)))                 # as in scripts/fetch_ogw1.py
            factors.append(q)
            # from the recorded file to the residual of the pipeline
            for k in positions:
                x = np.load(out / "scans" / f"D{k:02d}_f{f}.npy")[CROSS_PATHS]
                r = decimate(x, q)[:, onsets[fi]:onsets[fi] + R.shape[-1]] - phase_means[fi][phase_of(k)]
                err = check(f"recorded D{k} {f} kHz", r, R[fi, k - 1], 1e-3 * R[fi].std())
                print(f"  D{k} {f} kHz: residual from the 10 MHz file within {err:.2g} of the pipeline's", flush=True)
        scale_R = np.load(DATA / "ogw1" / "residuals.npz")["R"]
        scale_R = scale_R.reshape(-1, scale_R.shape[-1]).std()          # scripts/embed.py, array_signals
        np.savez(out / "common.npz", freqs=freqs, onset=np.array(onsets), factor=np.array(factors),
                 phase_mean=np.stack(phase_means), scale=np.float32(scale_R), positions=positions,
                 phase=np.array([phase_of(k) for k in positions]), length=R.shape[-1])

    def save_zone_head(key, DI, **refs):
        """Fit the fold-0 zone classifier on all-frequency log DI maps and store it."""
        F = np.concatenate([t3.log_di(DI[fi]) for fi in range(len(freqs))], 1)   # (28, 3 * 36)
        m = heads.logistic_regression(C=0.1).fit(F[tr], zone[tr])
        expected = m.predict_proba(F[te])
        check(f"{key} zone scores", expected,
              heads.predict_proba(lambda: heads.logistic_regression(C=0.1), F, zone, tr, te), 1e-12)
        save_logistic(out / f"{key}.npz", m, F[te], expected=expected, features=F[te], zone=zone[te], **refs)

    for key in methods:
        if (out / f"{key}.npz").exists():
            continue
        if key == "residual_energy":
            drift = np.stack([[(B[fi][t3.baselines_of(q)] ** 2).mean(-1).mean(0) for q in range(3)]
                              for fi in range(len(freqs))])                     # (F, phase, P)
            DI = np.stack([t3.di_energy(R[fi], B[fi]) for fi in range(len(freqs))])
            save_zone_head(key, DI, drift=drift)
        else:
            fr, fb = EMBEDDINGS / "ogw1_residuals" / f"{key}.npy", EMBEDDINGS / "ogw1_baselines" / f"{key}.npy"
            if not (fr.exists() and fb.exists()):
                print(f"  [skip] {key}: no OGW-1 embeddings", flush=True)
                continue
            ER, EB = np.load(fr).astype(np.float32), np.load(fb).astype(np.float32)
            mu_std, sd_std, mu_phase, spread = [], [], [], []
            for fi in range(len(freqs)):
                flat = EB[fi].reshape(-1, EB.shape[-1])
                mu, sd = flat.mean(0), flat.std(0) + 1e-6                        # t3.standardise
                Bs = (EB[fi] - mu) / sd
                b = [Bs[t3.baselines_of(q)] for q in range(3)]
                mu_std.append(mu)
                sd_std.append(sd)
                mu_phase.append(np.stack([bq.mean(0) for bq in b]))
                spread.append(np.stack([np.linalg.norm(bq - bq.mean(0), axis=-1).mean(0) for bq in b]))
            DI = np.stack([t3.di_embedding(ER[fi], EB[fi]) for fi in range(len(freqs))])
            for fi in range(len(freqs)):                                       # the stored statistics give DI
                for k in te:
                    q = phase_of(k + 1)
                    di = np.linalg.norm((ER[fi, k] - mu_std[fi]) / sd_std[fi] - mu_phase[fi][q], axis=-1) / spread[fi][q]
                    check(f"{key} DI", di, DI[fi, k], 1e-4 * DI[fi, k].max())
            save_zone_head(key, DI, mu_std=np.stack(mu_std), sd_std=np.stack(sd_std),
                           mu_phase=np.stack(mu_phase), spread=np.stack(spread))
        print(f"  table 5: {NAMES[key]} ready", flush=True)


def main():
    """Prepare the requested tables (existing files are kept unless --redo)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables", type=int, nargs="+", default=list(TABLES), choices=list(TABLES))
    ap.add_argument("--redo", action="store_true", help="delete and rebuild the tables' folders")
    args = ap.parse_args()
    manifest = BUNDLE / "manifest.json"
    done = json.loads(manifest.read_text()) if manifest.exists() else {}
    for n in args.tables:
        out = BUNDLE / f"table{n}"
        if args.redo and out.exists():
            import shutil
            shutil.rmtree(out)
        out.mkdir(parents=True, exist_ok=True)
        print(f"table {n}: {TABLES[n]['task']}", flush=True)
        ok = {3: table3, 4: table4, 5: table5}[n](out, TABLES[n]["methods"])
        done[f"table{n}"] = sorted(p.stem for p in out.glob("*.npz") if p.stem != "common") if ok is not False else []
    with open(manifest, "w") as fh:
        json.dump(done, fh, indent=1)


if __name__ == "__main__":
    main()
