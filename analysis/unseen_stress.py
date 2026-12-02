"""Codex 'reserve one unseen slot': unseen-circuit stacker trained on a mix of clean, biased and speed-shrunk simulations.

Reuses analysis/unseen_stack.py unchanged (its source up to the '# ---- data' marker is exec'd, so features, targets,
scoring and the metric are identical), and replaces its audio-noise helper, which only reproduces lap / clip multipliers
(sd, seed), by one that also replays src/drive_match.py's NOISE_BIAS and NOISE_SHRINK on the identical draws, so the
stacker features are computed from exactly the perturbed speeds the drive matching and refinement saw.
Compares, with leave-one-circuit-out over the six sim circuits and with every eval run scored on perturbations (seeds)
that no stacker saw in training:
  S0  trained on the BASE runs (what v4m / v5m used: lagc noisy seed 0, clean, noisy seed 1)
  S1  trained on BASE + STRESS runs (clean, noisy, biased, shrunk)   [primary]
  S1h same with the stress runs at weight WS (sensitivity)
usage: python analysis/unseen_stress.py <data> <speed_dir> <spec.json> [<test_rows.csv> <out.csv>]
spec.json: {"base":[run...], "stress":[run...], "eval":[run...]}, run = {"name","dir","lap","clip","seed","bias","sa","sb","cond"}
  (sa/sb = NOISE_SHRINK a:b, default 1:0; cond labels the eval group: clean | plain | stress | mismatch)
env: A (shrink list, default 0.5:0.75), BEST_A (written test rows, default 0.5), WS (S1h weight), OUT_JSON, as unseen_stack.py
"""
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault("PATH_STACK", "1")
os.environ.setdefault("A", "0.5:0.75")
os.environ.setdefault("BEST_A", "0.5")
os.environ.setdefault("TEST_SCALE", "1.0")  # fine-tuned test audio: v4l recipe
SPEC = json.load(open(sys.argv[3]))
ARGV = sys.argv[:]
src = open(HERE / "unseen_stack.py").read().split("# ---------------- data")[0]
sys.argv = [ARGV[0], ARGV[1], ARGV[2], str(SPEC["base"][0]["dir"])] + ARGV[4:]
os.environ["NOISES"] = "0:0:0"
exec(compile(src, str(HERE / "unseen_stack.py"), "exec"))  # noqa: S102  (defines everything used below)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def perturbed(r):
    """drive_match.py order: lap factors, clip factors on train clips in sorted order, then bias / shrink."""
    spd = dict(BASE_SPD)
    keys = sorted(set(BASE_SPD) | set(TEST_SPD))
    if r["lap"] > 0 or r["clip"] > 0:
        rng = np.random.default_rng(int(r["seed"]))
        lap = fo.lap_id
        lapf = {l: 1 + r["lap"] * rng.standard_normal() for l in sorted(lap.astype(str).unique())}
        for c in keys:
            if c in tr.index:
                spd[c] = spd[c] * lapf[str(lap.get(c, c))] * (1 + r["clip"] * rng.standard_normal())
    nb, sa, sb = r.get("bias", 0.0), r.get("sa", 1.0), r.get("sb", 0.0)
    if nb or sa != 1.0 or sb:
        for c in sorted(spd):
            if c in tr.index:
                m = max(spd[c].mean(), 1.0)
                spd[c] = spd[c] * (1 + nb) * (sa * m + sb) / m
    return spd


GROUPS = {k: SPEC.get(k, []) for k in ("base", "stress", "eval")}
DATA_RUNS = {}
for grp, lst in GROUPS.items():
    for r in lst:
        rows = sim_rows(Path(r["dir"]))
        F = feats(rows, perturbed(r))
        es, ee = errs(rows)
        F["y_s"], F["y_e"], F["trk"] = es, ee, rows.track.to_numpy()
        if "tf" not in globals():
            ids0 = rows.index
            tp, tf = truth(ids0)
        F[[f"y_p{i}" for i in range(6)]] = path_err(rows, tf).reshape(6, -1).T
        DATA_RUNS[r["name"]] = (rows, F)
        print(f"{grp}/{r['name']}: {len(rows)} rows, mean audio speed {F['am'].median():.2f}, "
              f"|e_start| med {np.median(np.abs(es)):.2f}", flush=True)
TRKS = sorted(next(iter(DATA_RUNS.values()))[0].track.unique())
TRIP = {"tri0": [t for t in TRKS if t[5:] in ("hungarian", "singapore", "british")],
        "tri1": [t for t in TRKS if t[5:] in ("japanese", "canadian", "bahrain")]}
WS = float(os.environ.get("WS", "0.5"))
CONFIGS = {"S0": [(r["name"], 1.0) for r in GROUPS["base"]],
           "S1": [(r["name"], 1.0) for r in GROUPS["base"] + GROUPS["stress"]],
           "S1h": [(r["name"], 1.0) for r in GROUPS["base"]] + [(r["name"], WS) for r in GROUPS["stress"]]}
if not GROUPS["stress"]:
    CONFIGS = {"S0": CONFIGS["S0"]}


def fit_w(Ftr, y, w):
    """model().fit with sample weights; all-ones weights are passed as None so S0 reproduces unseen_stack.py exactly."""
    return model().fit(Ftr, np.clip(y, -40, 40), sample_weight=None if np.all(w == 1) else w)


def fitp(Ftr, w, ytr, Fte):
    return fit_w(Ftr, ytr, w).predict(Fte)


def stack_train(cfg, hold):
    """Training frame (excluding circuit `hold`, None = all) and sample weights for config cfg."""
    fr, w = [], []
    for nm, wt in CONFIGS[cfg]:
        g = DATA_RUNS[nm][1]
        g = g[g.trk != hold] if hold else g
        fr.append(g)
        w.append(np.full(len(g), wt))
    return pd.concat(fr), np.concatenate(w)


# ---------------- LOCO models: fit once per (config, held-out circuit), predict every eval run's rows of that circuit
PRED = {c: {nm: [np.zeros(len(DATA_RUNS[nm][0])), np.zeros(len(DATA_RUNS[nm][0])), np.zeros((6, len(DATA_RUNS[nm][0])))]
            for nm in (r["name"] for r in GROUPS["eval"])} for c in CONFIGS}
for cfg in CONFIGS:
    for h in TRKS:
        Ftr, w = stack_train(cfg, h)
        Ptr = pfeats(Ftr)
        yp = np.concatenate([Ftr[f"y_p{i}"].to_numpy() for i in range(6)])
        wp = np.tile(w, 6)
        mS = fit_w(Ftr[END_F], Ftr.y_s, w)
        mE = fit_w(Ftr[END_F], Ftr.y_e, w)
        mP = fit_w(Ptr, yp, wp)
        for r in GROUPS["eval"]:
            nm = r["name"]
            rows, F = DATA_RUNS[nm]
            te = (F.trk == h).to_numpy()
            PRED[cfg][nm][0][te] = mS.predict(F.loc[te, END_F])
            PRED[cfg][nm][1][te] = mE.predict(F.loc[te, END_F])
            PRED[cfg][nm][2][:, te] = mP.predict(pfeats(F[te])).reshape(6, -1)
        print(f"  fitted {cfg} hold {h}", flush=True)

RES = []
for r in GROUPS["eval"]:
    nm = r["name"]
    rows, F = DATA_RUNS[nm]
    base = tw(to_sub(rows), tp)
    for cfg in CONFIGS:
        ps, pe, pp = PRED[cfg][nm]
        for a in AS:
            new = tw(to_sub(rows, ps=ps, pe=pe, pp=pp, a=a), tp)
            d = new - base
            RES.append(dict(run=nm, cond=r.get("cond", ""), seed=r["seed"], cfg=cfg, a=a, base=base.mean(), new=new.mean(),
                            delta=d.mean(), tri0=d[TRIP["tri0"]].mean(), tri1=d[TRIP["tri1"]].mean(),
                            **{f"d_{t[5:9]}": d[t] for t in TRKS}))
R = pd.DataFrame(RES)
OJ = os.environ.get("OUT_JSON")
if OJ:
    R.to_csv(OJ, index=False)
pd.set_option("display.width", 250)
print(R.round(4).to_string(index=False))
print("\n=== mean stacked score by config / condition / a (delta = new - unstacked base)")
print(R.groupby(["cond", "cfg", "a"])[["base", "new", "delta", "tri0", "tri1"]].mean().round(4).to_string())

# ---------------- test rows with S1 (or the config named TEST_CFG)
TEST_CFG = os.environ.get("TEST_CFG", "S1")
if len(ARGV) > 5:
    trows = test_rows(ARGV[4])
    Ft = feats(trows, TEST_SPD)
    Ftr, w = stack_train(TEST_CFG, None)
    yp = np.concatenate([Ftr[f"y_p{i}"].to_numpy() for i in range(6)])
    ps = fitp(Ftr[END_F], w, Ftr.y_s, Ft[END_F])
    pe = fitp(Ftr[END_F], w, Ftr.y_e, Ft[END_F])
    pp = fitp(pfeats(Ftr), np.tile(w, 6), yp, pfeats(Ft))
    new = to_sub(trows, ps, pe, pp, a=BEST_A)
    print(f"test ({TEST_CFG}): {len(new)} unseen rows, start shift med {np.median(np.abs(BEST_A * ps)):.2f} m p90 "
          f"{np.percentile(np.abs(BEST_A * ps), 90):.2f}", flush=True)
    new.index.name = "clip_id"
    new.to_csv(ARGV[5])
    print(f"wrote {ARGV[5]}")
