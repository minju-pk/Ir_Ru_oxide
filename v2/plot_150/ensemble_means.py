#!/usr/bin/env python3
"""
조건 대표값 두 가지 — 대표 descriptor 10계열 × 30조건.

  (A) run 앙상블 평균 : C01–C05 의 601–1100 점유 step 가중 평균(run_means.csv)을 다시 평균.
                        A_sd = run 간 SD(ddof = 1), A_se = SD/√n (n = 값이 있는 run 수)
  (B) Boltzmann 가중  : 5 run 의 수락 프레임 전부(step 1–1100, adaptive 포함)를 모아 중복 제거 후 한 번씩,
                        p ∝ exp[−(E − E_min)/kT], T = 800 K (compare_ensembles.py 와 같은 식). 방문 횟수는 쓰지 않는다.
                        중복 제거 = 같은 occupation 해시 안에서 에너지 차 ≤ 0.005 eV. (111) S1 · S2 는 합치지 않는다(30조건).
                        NA 프레임(α 가 정의 안 됨)은 빼고 남은 무게로 다시 정규화, 그 몫을 B_valid_weight 로.

입력 : run_means.csv · ../results_150/{per_frame.csv, sro_region.csv}
출력 : ensemble_means.csv — 조건 × 계열 한 행. 있으면 멈춘다.

검증 (통과해야 출력을 쓴다)
  [1] 프레임별 값 → run별 601–1100 점유 가중 평균이 run_means.csv 와 같은가 (프레임 α 식이 aggregate_runs.py 와 같은지)
  [2] 깊이별 조성: (A) = 5 run 프레임을 한데 모아 점유 step 으로 가중 평균한 값과 같은가 (run 마다 창이 500 step 으로 같으므로)
  [3] (B) 확률 합 = 1, 벡터 계산과 math.fsum 스칼라 계산이 같은가
"""
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
NEW = HERE.parent / "results_150"
RUN_MEANS = HERE / "run_means.csv"
OUT = HERE / "ensemble_means.csv"

KB = 8.617333262145e-5          # eV/K
T_B = 800.0                     # (B) Boltzmann 온도
DEDUP_DE = 0.005                # eV — 같은 해시 안 이 이내면 같은 구조
WIN = (601, 1100)
TOL = 1e-9
K = ["case_id", "run_id", "frame"]
KEYS = ["case_id", "facet", "surf_id", "o_condition", "x_Ir_nominal"]
DEPTH = ["S_surf_avg", "S_sub_avg", "A_tb_abs", "G_star"]
GROUPS = {"surf": ("TS", "BS"), "sub": ("TSS", "BSS"), "bulk": ("bulk",)}
ALPHA = [f"a_in_{g}_m{m}" for g in GROUPS for m in (1, 2)]
SERIES = DEPTH + ALPHA

if OUT.exists():
    raise SystemExit(f"{OUT.name} 이 이미 있다 — 덮어쓰지 않는다")
t0 = time.time()

# ---------------------------------------------------------------- 프레임 값
pf = pd.read_csv(NEW / "per_frame.csv", dtype={"facet": str, "surf_id": str}, low_memory=False,
                 usecols=K + ["step_from", "step_to", "E_A_after_step_eV", "occ_sha256", "S_surf_avg", "S_sub_avg", "A_tb", "G_star"])
pf["A_tb_abs"] = pf.A_tb.abs()
parts = []
for ch in pd.read_csv(NEW / "sro_region.csv", chunksize=1_000_000, usecols=K + ["quantity", "region", "m", "n_pairs", "f_obs", "f_0"]):
    parts.append(ch[(ch.quantity == "alpha_in_region") & ch.m.isin((1, 2))].drop(columns="quantity"))
sro = pd.concat(parts, ignore_index=True)
for name, regions in GROUPS.items():       # 묶은 α = 1 − Σ n_pairs·f_obs / Σ n_pairs·f_0 (aggregate_runs.py 와 같은 식)
    s = sro[sro.region.isin(regions)]
    s = s.assign(num=s.n_pairs * s.f_obs, den=s.n_pairs * s.f_0).groupby(K + ["m"])[["num", "den"]].sum()
    a = (1 - s.num / s.den.where(s.den > 0)).unstack("m")
    a.columns = [f"a_in_{name}_m{m}" for m in a.columns]
    pf = pf.merge(a.reset_index(), on=K, how="left", validate="one_to_one")
print(f"프레임 {len(pf):,}개 읽음 ({time.time() - t0:.0f}s)")

# ---------------------------------------------------------------- [1] run_means.csv 재현
rm = pd.read_csv(RUN_MEANS, dtype={"facet": str, "surf_id": str})
w = (np.minimum(pf.step_to, WIN[1]) - np.maximum(pf.step_from, WIN[0]) + 1).clip(lower=0)
win = pf.assign(w=w)[w > 0]
chk = []
for s in SERIES:
    v = win[s].to_numpy(float)
    ok = np.isfinite(v)
    g = win.assign(wv=np.where(ok, win.w, 0), wx=np.where(ok, win.w * v, 0)).groupby(["case_id", "run_id"])[["wv", "wx"]].sum()
    chk.append((g.wx / g.wv.where(g.wv > 0)).rename("re").reset_index().assign(series=s))
chk = pd.concat(chk).merge(rm[["case_id", "run_id", "series", "mean"]], on=["case_id", "run_id", "series"], validate="one_to_one")
assert len(chk) == 1500 and (chk.re.isna() == chk["mean"].isna()).all()
err1 = (chk.re - chk["mean"]).abs().max()
assert err1 < TOL, err1
print(f"[1] 프레임 값 → run별 601–1100 평균 = run_means.csv: 1,500개 값, 최대 |차| {err1:.1e}")

# ---------------------------------------------------------------- (A) run 앙상블 평균
A = (rm[rm.series.isin(SERIES)].groupby(KEYS + ["series"], dropna=False)     # run_means 의 부호 있는 A_tb 는 대표가 아님
       .agg(A_mean=("mean", "mean"), A_sd=("mean", lambda v: v.std(ddof=1)), A_n_runs=("mean", "count"),
            A_valid_fraction=("valid_fraction", "mean"))
       .reset_index())
A["A_se"] = A.A_sd / np.sqrt(A.A_n_runs)
assert len(A) == 300 and A.case_id.nunique() == 30

# [2] 깊이별 조성: 5 run 프레임을 한데 모은 점유 가중 평균과 같은가
pool = win.groupby("case_id").apply(lambda g: pd.Series({s: np.average(g[s], weights=g.w) for s in DEPTH}), include_groups=False)
pool = pool.reset_index().melt(id_vars="case_id", var_name="series", value_name="pooled")
err2 = A.merge(pool, on=["case_id", "series"], validate="one_to_one").pipe(lambda d: (d.A_mean - d.pooled).abs().max())
assert err2 < TOL, err2
print(f"[2] (A) 깊이별 조성 = 5 run 프레임 합친 점유 가중 평균: 최대 |차| {err2:.1e}")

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
print(f"(B) 중복 제거: 프레임 {len(pf):,} → unique {len(u):,}")
rows, err3 = [], 0.0
for cid, g in u.groupby("case_id"):
    E = g.E_A_after_step_eV.to_numpy()
    p = np.exp(-(E - E.min()) / (KB * T_B))
    p /= p.sum()
    assert abs(p.sum() - 1) < 1e-12
    q = [math.exp(-(e - E.min()) / (KB * T_B)) for e in E]          # [3] 스칼라 재계산
    z = math.fsum(q)
    err3 = max(err3, abs(math.fsum(qi * x for qi, x in zip(q, g.S_surf_avg)) / z - float(p @ g.S_surf_avg)))
    share = pd.Series(p, index=g.run_id.to_numpy()).groupby(level=0).sum()
    for s in SERIES:
        v = g[s].to_numpy(float)
        ok = np.isfinite(v)
        pv = p[ok].sum()
        rows.append({"case_id": cid, "series": s,
                     "B_mean": float(p[ok] @ v[ok] / pv) if pv > 1e-12 else np.nan,
                     "B_valid_weight": float(pv), "B_neff": float(1 / (p @ p)),
                     "B_top_run": share.idxmax(), "B_top_run_share": float(share.max()),
                     "B_n_unique": len(g)})
assert err3 < TOL, err3
print(f"[3] (B) 확률 합 = 1, 스칼라 재계산 최대 |차| {err3:.1e}")
B = pd.DataFrame(rows)

# ---------------------------------------------------------------- 출력
out = A.merge(B, on=["case_id", "series"], validate="one_to_one")
assert len(out) == 300
out.to_csv(OUT, index=False)
print(f"→ {OUT.name} ({len(out)}행). B_valid_weight < 0.5: {int((out.B_valid_weight < 0.5).sum())}개 · "
      f"A_n_runs < 5: {int((out.A_n_runs < 5).sum())}개 · 지배 run 몫 중앙값 {out.drop_duplicates('case_id').B_top_run_share.median():.2f}")
print(f"끝 ({time.time() - t0:.0f}s)")
