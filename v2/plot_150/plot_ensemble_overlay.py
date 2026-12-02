#!/usr/bin/env python3
"""
시작 의존성 그림(SD1–SD4) 위에 조건 대표값 두 가지를 얹은 그림 EN1–EN4.

  칸 왼쪽  연한 점 5개 = C01–C05 의 601–1100 평균 (run_means.csv, plot_start_dependence.py 와 같은 색 · 마커)
  칸 오른쪽 검정 점    = (A) 5 run 평균 ± run 간 SD
           빨강 점    = (B) Boltzmann 800 K (ensemble_means.py)
속 빈 마커 = 유효 비율 < 0.5 — 연한 점 valid_fraction · 검정 A_valid_fraction(run 평균) · 빨강 B_valid_weight.
값이 없으면 찍지 않는다. 값이 있는 run 이 1개면 오차막대 없음.

입력 : run_means.csv · ensemble_means.csv
출력 : figures_ensemble/fig_EN{1..4}_*.png · .pdf. 있으면 멈춘다.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.lines import Line2D
import scienceplots  # noqa: F401  (style 등록용)

HERE = Path(__file__).resolve().parent
OUTDIR = HERE / "figures_ensemble"
FACETS = ("100", "110", "111")
GROUPS = {"100": [("Orich", None, "O-rich"), ("stoich", None, "Stoich"), ("Opoor", None, "O-poor")],
          "111": [("Orich", None, "O-rich"), ("stoich", "S1", "S1"), ("stoich", "S2", "S2"), ("Opoor", None, "O-poor")]}
GROUPS["110"] = GROUPS["100"]
IR = (0.25, 0.50, 0.75)
RUNS = {"C01": ("#1f77b4", "o"), "C02": ("#d95f02", "s"), "C03": ("#1b9e77", "^"),
        "C04": ("#9467bd", "D"), "C05": ("#4d4d4d", "P")}            # plot_start_dependence.py 와 같은 짝
DX = dict(zip(RUNS, (-0.30, -0.22, -0.14, -0.06, 0.02)))          # 연한 점 = 칸 왼쪽
XA, XB = 0.14, 0.26                                               # (A) · (B) = 칸 오른쪽
CA, CB = "black", "#c0392b"
LIGHT = 0.3                                                       # 연한 점 투명도
VALID_MIN = 0.5
GRID = "#bdbcb8"

# ── 그림 · 행 (계열, y 라벨, YLIM, Y_MAJOR, Y_MINOR) — 숫자만 바꾸면 그 행만 바뀜, None 이면 자동/미표시 ──
FIGS = {
    "fig_EN1_depth_S": [
        ("S_surf_avg", r"$S_\mathrm{surf}$ (avg)", (-0.9, 0.45), 0.4, 0.2),
        ("S_sub_avg", r"$S_\mathrm{sub}$ (avg)", (-0.9, 0.45), 0.4, 0.2)],
    "fig_EN2_depth_Atb_G": [
        ("A_tb_abs", r"$|A_\mathrm{tb}|$", (-0.03, 0.32), 0.1, 0.05),
        ("G_star", r"$G^{*}$", (0.0, 0.32), 0.1, 0.05)],
    "fig_EN3_alpha_m1": [
        ("a_in_surf_m1", "$\\alpha_\\mathrm{in}$, m = 1\nsurface (TS+BS)", (-0.4, 0.65), 0.2, 0.1),
        ("a_in_sub_m1", "$\\alpha_\\mathrm{in}$, m = 1\nsubsurface (TSS+BSS)", (-0.4, 0.65), 0.2, 0.1),
        ("a_in_bulk_m1", "$\\alpha_\\mathrm{in}$, m = 1\nbulk", (-0.4, 0.65), 0.2, 0.1)],
    "fig_EN4_alpha_m2": [
        ("a_in_surf_m2", "$\\alpha_\\mathrm{in}$, m = 2\nsurface (TS+BS)", (-0.65, 0.5), 0.2, 0.1),
        ("a_in_sub_m2", "$\\alpha_\\mathrm{in}$, m = 2\nsubsurface (TSS+BSS)", (-0.65, 0.5), 0.2, 0.1),
        ("a_in_bulk_m2", "$\\alpha_\\mathrm{in}$, m = 2\nbulk", (-0.65, 0.5), 0.2, 0.1)],
}

if any((OUTDIR / f"{n}.png").exists() or (OUTDIR / f"{n}.pdf").exists() for n in FIGS):
    raise SystemExit(f"{OUTDIR} 에 그림이 이미 있다 — 덮어쓰지 않는다")

plt.style.use(["science", "notebook"])
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Pretendard', 'Liberation Sans', 'DejaVu Sans', 'Arial'],
    'mathtext.fontset': 'dejavusans',
    'text.usetex': False,
    'pdf.fonttype': 42, 'ps.fonttype': 42,
    'font.size': 10, 'axes.labelsize': 10, 'axes.titlesize': 11,
    'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5,
    'legend.fontsize': 9, 'legend.frameon': False,
    'figure.dpi': 100, 'savefig.dpi': 300, 'savefig.bbox': 'tight',
})

d = pd.read_csv(HERE / "run_means.csv", dtype={"facet": str, "surf_id": str})
e = pd.read_csv(HERE / "ensemble_means.csv", dtype={"facet": str, "surf_id": str})
assert len(e) == 300


def xpos(facet, o, sid, x):
    """묶음 g · Ir 순서 i → x = 3g + i (모든 조성 칸 등간격, 묶음 경계는 칸 사이 가운데)."""
    for g, (go, gs, _) in enumerate(GROUPS[facet]):
        if go == o and (gs is None or gs == sid):
            return 3 * g + IR.index(round(x, 2))
    raise KeyError((facet, o, sid))


for t in (d, e):
    t["x"] = [xpos(*k) for k in t[["facet", "o_condition", "surf_id", "x_Ir_nominal"]].itertuples(index=False)]
OUTDIR.mkdir(exist_ok=True)


def dots(ax, x, y, hollow, color, size, z, **kw):
    """속 찬 점 · 속 빈 점을 나눠 찍는다."""
    for h in (False, True):
        m = hollow == h
        if m.any():
            ax.scatter(x[m], y[m], s=size, lw=1.0, zorder=z, facecolor="white" if h else color, edgecolor=color, **kw)


for name, rows in FIGS.items():
    fig, axes = plt.subplots(len(rows), 3, figsize=(16, 2.6 * len(rows) + 0.6), sharey="row",
                             gridspec_kw={"width_ratios": [3, 3, 4]}, constrained_layout=True)   # 칸 수 9 : 9 : 12 → 칸 폭 같음
    outside = []
    for i, (series, ylabel, ylim, ymaj, ymin) in enumerate(rows):
        for j, fc in enumerate(FACETS):
            ax = axes[i, j]
            g = d[(d.series == series) & (d.facet == fc) & d["mean"].notna()]
            s = e[(e.series == series) & (e.facet == fc)]
            ax.axhline(0, color=GRID, lw=0.9, ls="--", zorder=0)
            for b in range(1, len(GROUPS[fc])):
                ax.axvline(3 * b - 0.5, color=GRID, lw=0.6, zorder=0)
            for rid, (col, mk) in RUNS.items():            # 연한 점
                r = g[g.run_id == rid]
                dots(ax, r.x + DX[rid], r["mean"], r.valid_fraction < VALID_MIN, col, 24, 2, marker=mk, alpha=LIGHT)
            a = s[s.A_mean.notna()]                          # (A) 5 run 평균 ± SD
            ax.errorbar(a.x + XA, a.A_mean, yerr=a.A_sd.fillna(0), fmt="none", ecolor=CA, elinewidth=1.2, capsize=2.5, zorder=3)
            dots(ax, a.x + XA, a.A_mean, a.A_valid_fraction < VALID_MIN, CA, 40, 4, marker="o")
            b_ = s[s.B_mean.notna()]                         # (B) Boltzmann 800 K
            dots(ax, b_.x + XB, b_.B_mean, b_.B_valid_weight < VALID_MIN, CB, 36, 5, marker="o")
            if ylim is not None:
                vals = pd.concat([g["mean"], a.A_mean - a.A_sd.fillna(0), a.A_mean + a.A_sd.fillna(0), b_.B_mean])
                outside += [f"{series} ({fc}) {v:+.3f}" for v in vals if not ylim[0] <= v <= ylim[1]]
            ax.set_xlim(-0.5, 3 * len(GROUPS[fc]) - 0.5)
            ax.set_xticks(range(3 * len(GROUPS[fc])))
            ax.set_xticklabels(["25", "50", "75"] * len(GROUPS[fc]) if i == len(rows) - 1 else [])
            ax.xaxis.set_minor_locator(ticker.NullLocator())
            ax.tick_params(axis="x", top=False)
            if i == 0:
                ax.set_title(f"({fc})")
            if i == len(rows) - 1:      # Ir 눈금 아래 O 조건 묶음, 그 아래 "Ir (%)" (보조 x축에 달아 겹치지 않게)
                sec = ax.secondary_xaxis("bottom")
                sec.set_xticks([3 * g_ + 1 for g_ in range(len(GROUPS[fc]))], [lab for _, _, lab in GROUPS[fc]])
                sec.tick_params(axis="x", length=0, pad=16, top=False)
                sec.xaxis.set_minor_locator(ticker.NullLocator())
                sec.set_xlabel("Ir (%)")
            if j == 0:
                ax.set_ylabel(ylabel)
            # ── 축 범위 · 눈금 (FIGS 표의 숫자) ──
            if ylim is not None: ax.set_ylim(*ylim)
            if ymaj is not None: ax.yaxis.set_major_locator(ticker.MultipleLocator(ymaj))
            ax.yaxis.set_minor_locator(ticker.MultipleLocator(ymin) if ymin is not None else ticker.NullLocator())
    handles = [Line2D([], [], ls="", marker=mk, color=col, alpha=LIGHT + 0.1, markersize=6, label=rid) for rid, (col, mk) in RUNS.items()]
    handles += [Line2D([], [], ls="-", marker="o", color=CA, markersize=6, label="5-run mean ± SD"),
                Line2D([], [], ls="", marker="o", color=CB, markersize=6, label="Boltzmann (800 K)")]
    if name.startswith(("fig_EN3", "fig_EN4")):
        handles.append(Line2D([], [], ls="", marker="o", markerfacecolor="white", markeredgecolor="#4d4d4d",
                              markersize=6, label=f"open: valid fraction < {VALID_MIN}"))
    fig.legend(handles=handles, loc="outside upper center", ncol=len(handles))
    for ext in ("png", "pdf"):
        fig.savefig(OUTDIR / f"{name}.{ext}")
    plt.close(fig)
    print(f"{name}: y 범위 밖 {len(outside)}개" + (f" — {outside}" if outside else ""))
print(f"→ {OUTDIR}")
