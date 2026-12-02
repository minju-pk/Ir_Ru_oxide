#!/usr/bin/env python3
"""
3D α (층을 나누지 않는 α) — 150구조 (30조건 × C01–C05).

입력 : ../../results_150/sro_layer.csv.gz   층 쌍 × 껍질 행 — 거리 3.15 · 3.57 Å 행만 골라 다시 모은다
       ../../results_150/per_frame.csv      점유 step · 에너지 · occupation 해시
       ../../plot_150/run_means.csv · ensemble_means.csv   대조용
       MC 폴더(results_150/run_params.json 의 mc_dir)/<조건>/<run>/   궤적 — 직접 계산 대조 (run 3개)
출력 : alpha3d_150_runs.csv · alpha3d_150_ensemble.csv — plot_150/run_means.csv · ensemble_means.csv 와 같은 형식 (+ n_pairs).
       있으면 멈춘다.

계열 : bulk_m*      두 원자 모두 bulk인 pair        m = 1 = 3.15 Å(모서리 공유) · m = 2 = 3.57 Å(꼭짓점 공유)
       bulk_in_m*   그중 같은 층 pair
       bulk_out_m*  그중 다른 층 pair
       ss_m2        표면–차표면 pair (TS–TSS ∪ BS–BSS). m = 1 pair는 없다
α    : 프레임마다 α = 1 − Σ n_pairs·f_obs / Σ n_pairs·f_0. Σ = 0이면 NA.
       f_0 = 층 조성 기준 (같은 층 = f_0,in · 다른 층 = f_0,out, 스펙 그대로)
region · (A) · (B) : run_descriptors_150.py 의 region, plot_150/ensemble_means.py 와 같은 방식

검증 (assert)
  [1] run 3개(facet마다 x0.50 S1 stoich C01)를 궤적에서 직접 계산 → 다시 모은 Σ관측 · Σ기대 · pair 수와 프레임마다 같다
  [2] 층 안 껍질이 같은 경우((100) m = 1 · (110) m = 1 · 2) bulk_in 의 run 평균 = run_means.csv 의 a_in_bulk (150 run)
  [3] (B) unique 프레임 수 = ensemble_means.csv 의 B_n_unique (30조건), 확률 합 = 1
"""
import json
import time
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from ase.io import iread, read
from ase.neighborlist import neighbor_list

HERE = Path(__file__).resolve().parent
V2 = HERE.parents[1]
sys.path.insert(0, str(V2))
from descriptors_v2.regions import compute_layer_id, find_vacuum_axis, get_regions  # noqa: E402

NEW = V2 / "results_150"
P150 = V2 / "plot_150"
MC = (V2 / json.loads((NEW / "run_params.json").read_text())["mc_dir"]).resolve()   # run_descriptors_150.py 를 돌린 MC 폴더
OUT_RUN = HERE / "alpha3d_150_runs.csv"
OUT_ENS = HERE / "alpha3d_150_ensemble.csv"

SHELL_R = {1: 3.15, 2: 3.57}     # Å
R_TOL = 0.1                      # Å
R_CUT = 3.8                      # Å
WIN = (601, 1100)
KB = 8.617333262145e-5           # eV/K
T_B = 800.0
DEDUP_DE = 0.005                 # eV
TOL = 1e-9
K = ["case_id", "run_id", "frame"]
KEYS = ["case_id", "facet", "surf_id", "o_condition", "x_Ir_nominal"]
GROUPS = ("bulk", "bulk_in", "bulk_out", "ss")
SERIES = [f"{g}_m{m}" for g in GROUPS for m in (1, 2) if (g, m) != ("ss", 1)]
CHECK_RUNS = [(f"{f}_S1_stoich_Ir50", "C01") for f in ("100", "110", "111")]

if OUT_RUN.exists() or OUT_ENS.exists():
    raise SystemExit(f"{HERE.name}/ 에 150구조 결과가 이미 있다 — 덮어쓰지 않는다")
t0 = time.time()

# ---------------------------------------------------------------- sro_layer → 3.15 · 3.57 Å 행
parts, lmap = [], []
for ch in pd.read_csv(NEW / "sro_layer.csv.gz", chunksize=1_000_000,
                      usecols=K + ["quantity", "region", "l", "l2", "shell_r", "n_pairs", "f_obs", "f_0"]):
    lmap.append(ch[ch.quantity == "alpha_in"][["case_id", "run_id", "l", "region"]].drop_duplicates())
    m = np.zeros(len(ch), dtype=int)
    for mm, r in SHELL_R.items():
        m[(np.abs(ch.shell_r - r) < R_TOL).to_numpy()] = mm
    parts.append(ch[m > 0].drop(columns=["quantity", "region", "shell_r"]).assign(m=m[m > 0]))
sro = pd.concat(parts, ignore_index=True)
lmap = pd.concat(lmap).drop_duplicates()
assert not lmap.duplicated(["case_id", "run_id", "l"]).any(), "한 층이 두 region에 걸침"
print(f"sro_layer: 3.15 · 3.57 Å 행 {len(sro):,}개 · run {lmap.groupby(['case_id', 'run_id']).ngroups}개 ({time.time() - t0:.0f}s)")

# 층 → region
for side in ("l", "l2"):
    sro = sro.merge(lmap.rename(columns={"l": side, "region": f"r_{side}"}), on=["case_id", "run_id", side], how="left")
assert sro[["r_l", "r_l2"]].notna().all().all(), "region 을 못 찾은 층이 있다"
bulk = (sro.r_l == "bulk") & (sro.r_l2 == "bulk")
same = sro.l == sro.l2
pair_ts = sro.r_l.str.cat(sro.r_l2, sep="-")
masks = {"bulk": bulk, "bulk_in": bulk & same, "bulk_out": bulk & ~same,
         "ss": pair_ts.isin(["TS-TSS", "TSS-TS", "BS-BSS", "BSS-BS"])}

# 프레임별 Σ관측 · Σ기대 · pair 수
sro = sro.assign(num=sro.n_pairs * sro.f_obs.fillna(0), den=sro.n_pairs * sro.f_0.fillna(0))
sums = {}
for g, mask in masks.items():
    for m in (1, 2):
        s = sro[mask & (sro.m == m)].groupby(K)[["num", "den", "n_pairs"]].sum()
        if (g, m) == ("ss", 1):
            assert len(s) == 0 or (s.n_pairs == 0).all(), "표면–차표면 3.15 Å pair 가 있다"
            continue
        npair = s.groupby(["case_id", "run_id"]).n_pairs.agg(["min", "max"])
        assert (npair["min"] == npair["max"]).all(), (g, m, "pair 수가 프레임마다 다름")
        sums[f"{g}_m{m}"] = s
del sro

# ---------------------------------------------------------------- 프레임 표
pf = pd.read_csv(NEW / "per_frame.csv", dtype={"facet": str, "surf_id": str}, low_memory=False,
                 usecols=KEYS + ["run_id", "frame", "step_from", "step_to", "E_A_after_step_eV", "occ_sha256"])
pf = pf.set_index(K)
npairs = {}
for key in list(sums):
    s = sums[key].reindex(pf.index)
    have = s.n_pairs.notna().groupby(["case_id", "run_id"]).agg(["all", "any"])
    assert (have["all"] == have["any"]).all(), (key, "일부 프레임만 행이 없는 run")   # 없으면 run 전체가 없음 (예: (111) 층 안 3.15 Å)
    s = sums[key] = s.fillna(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        pf[key] = np.where(s.den > 0, 1 - s.num / s.den.where(s.den > 0), np.nan)
    npairs[key] = s.n_pairs.groupby(["case_id", "run_id"]).first()
pf = pf.reset_index()
print(f"프레임 {len(pf):,}개 · 계열 {len(SERIES)}개 ({time.time() - t0:.0f}s)")

# ---------------------------------------------------------------- [1] 직접 계산 대조 (run 3개)
for cid, rid in CHECK_RUNS:
    run = MC / cid / rid
    ref = read(run / "initial_structure.xyz")
    sym = np.array(ref.get_chemical_symbols())
    cat = np.where(sym != "O")[0]
    layer = compute_layer_id(ref, cat)
    reg = get_regions(ref, layer, axis=find_vacuum_axis(ref))
    pi, pj, pdist = neighbor_list("ijd", ref[cat], R_CUT)
    keep = pi < pj
    pi, pj, pdist = pi[keep], pj[keep], pdist[keep]
    shell = np.zeros(len(pi), dtype=int)
    for m, r in SHELL_R.items():
        shell[np.abs(pdist - r) < R_TOL] = m
    assert (shell > 0).all()
    b = reg["bulk"][pi] & reg["bulk"][pj]
    sm = layer[pi] == layer[pj]
    ss = ((reg["TS"][pi] & reg["TSS"][pj]) | (reg["TSS"][pi] & reg["TS"][pj])
          | (reg["BS"][pi] & reg["BSS"][pj]) | (reg["BSS"][pi] & reg["BS"][pj]))
    gm = {"bulk": b, "bulk_in": b & sm, "bulk_out": b & ~sm, "ss": ss}

    s = np.array([np.array(f.get_chemical_symbols())[cat] == "Ir"
                  for f in iread(str(run / "accepted_states.xyz"), index=":")], dtype=float)
    n_layers = int(layer.max()) + 1
    onehot = np.eye(n_layers)[layer]
    n_ir, n_l = s @ onehot, onehot.sum(axis=0)
    x_l = n_ir / n_l
    f0_in = 2 * n_ir * (n_l - n_ir) / (n_l * (n_l - 1))
    for key in SERIES:
        g, m = key.rsplit("_m", 1)
        sel = gm[g] & (shell == int(m))
        obs = np.abs(s[:, pi[sel]] - s[:, pj[sel]]).sum(axis=1)
        la, lb = np.minimum(layer[pi[sel]], layer[pj[sel]]), np.maximum(layer[pi[sel]], layer[pj[sel]])
        exp = np.zeros(len(s))
        for (a, c2), c in zip(*np.unique(np.stack([la, lb], 1), axis=0, return_counts=True)):
            exp += c * (f0_in[:, a] if a == c2 else x_l[:, a] * (1 - x_l[:, c2]) + (1 - x_l[:, a]) * x_l[:, c2])
        r = sums[key].loc[(cid, rid)].sort_index()
        assert len(r) == len(s) and (r.n_pairs == sel.sum()).all(), (cid, key)
        assert np.abs(r.num.to_numpy() - obs).max() < 1e-6 and np.abs(r.den.to_numpy() - exp).max() < 1e-6, (cid, key)
print(f"[1] 직접 계산 = 다시 모은 값: run {len(CHECK_RUNS)}개 × 계열 {len(SERIES)}개, 프레임마다 ({time.time() - t0:.0f}s)")

# ---------------------------------------------------------------- run 평균 (601–1100)
w = (np.minimum(pf.step_to, WIN[1]) - np.maximum(pf.step_from, WIN[0]) + 1).clip(lower=0)
win = pf.assign(w=w)[w > 0]
assert (win.groupby(["case_id", "run_id"]).w.sum() == WIN[1] - WIN[0] + 1).all(), "수락 상태가 601–1100을 다 덮지 않음"
rows = []
for key in SERIES:
    v = win[key].to_numpy(float)
    ok = np.isfinite(v)
    d = win[KEYS + ["run_id"]].assign(w=win.w, wv=np.where(ok, win.w, 0), wx=np.where(ok, win.w * v, 0), n=1)
    g = d.groupby(KEYS + ["run_id"], dropna=False)[["w", "wv", "wx", "n"]].sum().reset_index()
    with np.errstate(invalid="ignore", divide="ignore"):
        g["mean"] = g.wx / g.wv
    g["n_pairs"] = g.set_index(["case_id", "run_id"]).index.map(npairs[key]).astype(int)
    rows.append(g.assign(series=key, valid_fraction=g.wv / g.w, n_frames=g.n))
runs = pd.concat(rows, ignore_index=True)[["case_id", "run_id", "facet", "surf_id", "o_condition", "x_Ir_nominal",
                                          "series", "mean", "valid_fraction", "n_frames", "n_pairs"]]
assert runs.groupby("series").size().eq(150).all()

# [2] bulk_in = 기존 a_in_bulk (층 안 껍질이 3.15 / 3.57 Å인 경우)
rm = pd.read_csv(P150 / "run_means.csv", dtype={"facet": str, "surf_id": str})
cmp = []
for facet, ms in (("100", (1,)), ("110", (1, 2))):
    for m in ms:
        a = runs[(runs.facet == facet) & (runs.series == f"bulk_in_m{m}")]
        b = rm[(rm.facet == facet) & (rm.series == f"a_in_bulk_m{m}")]
        cmp.append(a.merge(b, on=["case_id", "run_id"], validate="one_to_one", suffixes=("", "_ref")))
cmp = pd.concat(cmp)
assert len(cmp) == 45 + 2 * 45
err2 = (cmp["mean"] - cmp.mean_ref).abs().max()
assert err2 < TOL, err2
print(f"[2] bulk_in = run_means.csv a_in_bulk: {len(cmp)}개 값, 최대 |차| {err2:.1e}")

# ---------------------------------------------------------------- (A) run 앙상블 평균
A = (runs.groupby(KEYS + ["series"], dropna=False)
         .agg(A_mean=("mean", "mean"), A_sd=("mean", lambda v: v.std(ddof=1)), A_n_runs=("mean", "count"),
              A_valid_fraction=("valid_fraction", "mean"))
         .reset_index())
A["A_se"] = A.A_sd / np.sqrt(A.A_n_runs)
assert len(A) == 30 * len(SERIES)

# ---------------------------------------------------------------- (B) Boltzmann 800 K
pf = pf.sort_values(["case_id", "E_A_after_step_eV", "run_id", "frame"])
keep = []
for _, g in pf.groupby(["case_id", "occ_sha256"], sort=False):
    reps = []
    for i, e in zip(g.index, g.E_A_after_step_eV):
        if all(abs(e - r) > DEDUP_DE for r in reps):
            reps.append(e)
            keep.append(i)
u = pf.loc[keep]
rows = []
for cid, g in u.groupby("case_id"):
    E = g.E_A_after_step_eV.to_numpy()
    p = np.exp(-(E - E.min()) / (KB * T_B))
    p /= p.sum()
    assert abs(p.sum() - 1) < 1e-12
    share = pd.Series(p, index=g.run_id.to_numpy()).groupby(level=0).sum()
    for key in SERIES:
        v = g[key].to_numpy(float)
        ok = np.isfinite(v)
        pv = p[ok].sum()
        rows.append({"case_id": cid, "series": key,
                     "B_mean": float(p[ok] @ v[ok] / pv) if pv > 1e-12 else np.nan,
                     "B_valid_weight": float(pv), "B_neff": float(1 / (p @ p)),
                     "B_top_run": share.idxmax(), "B_top_run_share": float(share.max()),
                     "B_n_unique": len(g)})
B = pd.DataFrame(rows)

# [3] unique 수 = 기존 ensemble_means.csv
em = pd.read_csv(P150 / "ensemble_means.csv").drop_duplicates("case_id").set_index("case_id").B_n_unique
nu = B.drop_duplicates("case_id").set_index("case_id").B_n_unique
assert (nu.reindex(em.index) == em).all() and len(nu) == 30
print(f"[3] (B) unique 프레임 수 = ensemble_means.csv B_n_unique (30조건, 합 {nu.sum():,}), 확률 합 = 1")

# ---------------------------------------------------------------- 출력
ens = A.merge(B, on=["case_id", "series"], validate="one_to_one")
runs.to_csv(OUT_RUN, index=False)
ens.to_csv(OUT_ENS, index=False)
print(f"→ {OUT_RUN.name} ({len(runs)}행) · {OUT_ENS.name} ({len(ens)}행)  ({time.time() - t0:.0f}s)\n")

show = ens.pivot(index=["facet", "o_condition", "surf_id", "x_Ir_nominal"], columns="series", values=["A_mean", "B_mean"])
cols = [("A_mean", "bulk_m1"), ("B_mean", "bulk_m1"), ("A_mean", "bulk_m2"), ("B_mean", "bulk_m2"),
        ("A_mean", "bulk_out_m2"), ("A_mean", "ss_m2"), ("B_mean", "ss_m2")]
print(show[cols].round(3).to_string())
