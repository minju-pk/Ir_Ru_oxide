#!/usr/bin/env python3
"""
150구조 run별 대표 descriptor — MC 601–1100 점유 step 가중 평균.

입력 : ../results_150/{per_frame.csv, sro_region.csv}
출력 : run_means.csv — run(case_id × run_id) × 계열: mean · valid_fraction · n_frames. 있으면 멈춘다.

계열 : S_surf_avg · S_sub_avg · A_tb · A_tb_abs(프레임마다 |A_tb| 후 평균) · G_star
       a_in_{surf,sub,bulk}_m{1,2} — surf = TS∪BS, sub = TSS∪BSS. 묶은 α = 1 − Σ n_pairs·f_obs / Σ n_pairs·f_0
평균 : 프레임이 601–1100과 겹치는 점유 step 수로 가중, NA 프레임은 빼고 valid_fraction(유효 step 비율)을 함께 낸다
       (= feedback_20261006/02_timeseries/build_timeseries.py 의 m_601)

검증 (통과해야 출력을 쓴다)
  [1] 같은 함수로 기존 30구조(../results)를 집계 → block_se.csv 의 m_601과 같은가 (../results 가 없으면 건너뜀)
  [2] run별 S_surf · S_sub 가 MC 결과의 analysis/layer_fraction_table.csv 601–1100 step 평균과 같은가
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
V2 = HERE.parent
NEW, OLD = V2 / "results_150", V2 / "results"
OLD_SE = V2 / "feedback_20261006" / "02_timeseries" / "block_se.csv"
OUT = HERE / "run_means.csv"

KEYS = ["case_id", "run_id", "facet", "surf_id", "o_condition", "x_Ir_nominal"]
DEPTH = ["S_surf_avg", "S_sub_avg", "A_tb", "G_star"]
GROUPS = {"surf": ("TS", "BS"), "sub": ("TSS", "BSS"), "bulk": ("bulk",)}
ALPHA = [f"a_in_{g}_m{m}" for g in GROUPS for m in (1, 2)]
WIN = (601, 1100)
TOL = 1e-9

if OUT.exists():
    raise SystemExit(f"{OUT.name} 이 이미 있다 — 덮어쓰지 않는다")


def frame_alpha(sro):
    """region 행(alpha_in_region) → 프레임마다 a_in_{surf,sub,bulk}_m{1,2} (열 = 계열)."""
    assert sro[["n_pairs", "f_obs", "f_0"]].notna().all().all()
    parts = []
    for name, regions in GROUPS.items():
        s = sro[sro.region.isin(regions)]
        s = s.assign(num=s.n_pairs * s.f_obs, den=s.n_pairs * s.f_0).groupby(["case_id", "run_id", "frame", "m"])[["num", "den"]].sum()
        s["alpha"] = np.where(s.den > 0, 1 - s.num / s.den.where(s.den > 0), np.nan)
        parts.append(s.alpha.rename(lambda m: f"a_in_{name}_m{m}", level="m").reset_index())
    a = pd.concat(parts, ignore_index=True)
    return a.pivot(index=["case_id", "run_id", "frame"], columns="m", values="alpha").reset_index()


def run_means(pf):
    """run × 계열 601–1100 점유 가중 평균 (long). pf: 프레임 행, 계열 열 + step_from · step_to."""
    pf = pf.assign(w=(np.minimum(pf.step_to, WIN[1]) - np.maximum(pf.step_from, WIN[0]) + 1).clip(lower=0))
    pf = pf[pf.w > 0]
    assert (pf.groupby(["case_id", "run_id"]).w.sum() == WIN[1] - WIN[0] + 1).all(), "수락 상태가 601–1100을 다 덮지 않음"
    rows = []
    for s in [c for c in pf.columns if c in DEPTH + ["A_tb_abs"] + ALPHA]:
        v = pf[s].to_numpy(float)
        ok = np.isfinite(v)
        d = pf[KEYS].assign(w=pf.w, wv=np.where(ok, pf.w, 0), wx=np.where(ok, pf.w * v, 0), n=1)
        g = d.groupby(KEYS, dropna=False)[["w", "wv", "wx", "n"]].sum().reset_index()
        with np.errstate(invalid="ignore", divide="ignore"):
            g["mean"] = g.wx / g.wv
        rows.append(g.assign(series=s, valid_fraction=g.wv / g.w, n_frames=g.n)[KEYS + ["series", "mean", "valid_fraction", "n_frames"]])
    return pd.concat(rows, ignore_index=True)


def load(src, sro_file, quantity_filter):
    pf = pd.read_csv(src / "per_frame.csv", dtype={"facet": str, "surf_id": str}, low_memory=False,
                     usecols=KEYS + ["frame", "step_from", "step_to"] + DEPTH)
    pf["A_tb_abs"] = pf.A_tb.abs()
    cols = ["case_id", "run_id", "frame", "quantity", "region", "m", "n_pairs", "f_obs", "f_0"]
    parts = []
    for chunk in pd.read_csv(src / sro_file, chunksize=1_000_000, usecols=cols):
        keep = (chunk.quantity == "alpha_in_region") if quantity_filter else np.ones(len(chunk), bool)
        parts.append(chunk[keep & chunk.m.isin((1, 2))].drop(columns="quantity"))
    sro = pd.concat(parts, ignore_index=True)
    assert not sro.duplicated(["case_id", "run_id", "frame", "region", "m"]).any()
    return pf.merge(frame_alpha(sro), on=["case_id", "run_id", "frame"], how="left", validate="one_to_one")


t0 = time.time()
# ---------------------------------------------------------------- [1] 기존 30구조 재현 (../results 가 있을 때만)
if (OLD / "sro_long.csv").exists():
    old = run_means(load(OLD, "sro_long.csv", True))
    ref = pd.read_csv(OLD_SE, dtype={"facet": str, "surf_id": str})
    both = old.merge(ref[["case_id", "series", "m_601"]], on=["case_id", "series"], validate="one_to_one")
    both = both[both.m_601.notna() | both["mean"].notna()]
    assert set(both.series) == set(DEPTH) | {f"a_in_{g}_m{m}" for g in ("surf", "bulk") for m in (1, 2)}, sorted(set(both.series))
    assert (both.m_601.isna() == both["mean"].isna()).all()
    err1 = (both.m_601 - both["mean"]).abs().max()
    assert err1 < TOL, err1
    print(f"[1] 기존 30구조: {both.series.nunique()}계열 × {both.case_id.nunique()}구조 = {len(both)}개 값, block_se.csv m_601 와 최대 |차| {err1:.1e}  ({time.time() - t0:.0f}s)")
else:
    print(f"[1] 건너뜀 — {OLD.name}/sro_long.csv 없음")

# ---------------------------------------------------------------- 150구조
new = run_means(load(NEW, "sro_region.csv", False))
assert new.groupby("series").size().eq(150).all() and new.case_id.nunique() == 30
print(f"150구조: {len(new)}행 ({new.series.nunique()}계열 × 150 run)  ({time.time() - t0:.0f}s)")

# ---------------------------------------------------------------- [2] MC 결과의 layer_fraction_table 과 대조
mc = (V2 / json.loads((NEW / "run_params.json").read_text())["mc_dir"]).resolve()
lab = []
for (cid, rid), _ in new.groupby(["case_id", "run_id"]):
    fl = json.loads((mc / cid / rid / "metadata.json").read_text())["fixed_layers"]
    pop = pd.Series([c["total"] for c in fl["layer_counts_initial"]])
    reg = pd.Series(fl["layer_region_labels"])
    t = pd.read_csv(mc / cid / rid / "analysis" / "layer_fraction_table.csv", usecols=["global_step", "layer", "f_Ir"])
    t = t[t.global_step.between(*WIN)]
    t = t.assign(ir=t.f_Ir * pop[t.layer].to_numpy(), n=pop[t.layer].to_numpy(), r=reg[t.layer].to_numpy())
    x = lambda tags: t[t.r.isin(tags)].groupby("global_step")[["ir", "n"]].sum().pipe(lambda g: g.ir / g.n)
    xb = x({"bulk"})
    lab += [{"case_id": cid, "run_id": rid, "series": "S_surf_avg", "lab": (x({"top_surface", "bottom_surface"}) - xb).mean()},
            {"case_id": cid, "run_id": rid, "series": "S_sub_avg", "lab": (x({"top_subsurface", "bottom_subsurface"}) - xb).mean()}]
cmp = new.merge(pd.DataFrame(lab), on=["case_id", "run_id", "series"], validate="one_to_one")
assert len(cmp) == 300
err2 = (cmp["mean"] - cmp.lab).abs().max()
assert err2 < TOL, err2
print(f"[2] MC analysis 표: S_surf · S_sub × 150 run, 최대 |차| {err2:.1e}  ({time.time() - t0:.0f}s)")

# ---------------------------------------------------------------- 출력
new.to_csv(OUT, index=False)
low = new[new.series.str.startswith("a_in") & (new.valid_fraction < 0.5)]
print(f"→ {OUT.name}. valid_fraction < 0.5 인 α 값 {len(low)}개:",
      low.groupby("series").size().to_dict() if len(low) else "없음")
print(f"끝 ({time.time() - t0:.0f}s)")
