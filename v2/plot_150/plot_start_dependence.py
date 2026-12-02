#!/usr/bin/env python3
"""
시작 구조 의존성 그림 SD1–SD4 — 조건마다 C01–C05 의 MC 601–1100 평균을 점 5개로.
열 = facet, x = O 조건 묶음 × Ir %.

입력 : run_means.csv (aggregate_runs.py)
출력 : figures/fig_SD{1..4}_*.png · .pdf. 있으면 멈춘다.
속 빈 마커 = valid_fraction < 0.5 (α 가 정의된 점유 step 이 절반 미만). 값이 없는 run 은 찍지 않는다.
"""
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.lines import Line2D
import scienceplots  # noqa: F401  (style 등록용)

HERE = Path(__file__).resolve().parent
OUTDIR = HERE / "figures"
FACETS = ("100", "110", "111")
# x 묶음 (o_condition, surf_id → 라벨). (111) stoich 는 S1 · S2 두 묶음
GROUPS = {"100": [("Orich", None, "O-rich"), ("stoich", None, "Stoich"), ("Opoor", None, "O-poor")],
          "111": [("Orich", None, "O-rich"), ("stoich", "S1", "S1"), ("stoich", "S2", "S2"), ("Opoor", None, "O-poor")]}
GROUPS["110"] = GROUPS["100"]
IR = (0.25, 0.50, 0.75)
RUNS = {"C01": ("#1f77b4", "o"), "C02": ("#d95f02", "s"), "C03": ("#1b9e77", "^"),
        "C04": ("#9467bd", "D"), "C05": ("#4d4d4d", "P")}
DX = dict(zip(RUNS, (-0.18, -0.09, 0.0, 0.09, 0.18)))
VALID_MIN = 0.5
GRID = "#bdbcb8"

# ── 그림 · 행 (계열, y 라벨, YLIM, Y_MAJOR, Y_MINOR) — 숫자만 바꾸면 그 행만 바뀜, None 이면 자동/미표시 ──
FIGS = {
    "fig_SD1_depth_S": [
        ("S_surf_avg", r"$S_\mathrm{surf}$ (avg)", (-0.85, 0.45), 0.4, 0.2),
        ("S_sub_avg", r"$S_\mathrm{sub}$ (avg)", (-0.85, 0.45), 0.4, 0.2)],
    "fig_SD2_depth_Atb_G": [
        ("A_tb_abs", r"$|A_\mathrm{tb}|$", (-0.01, 0.32), 0.1, 0.05),
        ("G_star", r"$G^{*}$", (0.0, 0.32), 0.1, 0.05)],
    "fig_SD3_alpha_m1": [
        ("a_in_surf_m1", "$\\alpha_\\mathrm{in}$, m = 1\nsurface (TS+BS)", (-0.4, 0.65), 0.2, 0.1),
        ("a_in_sub_m1", "$\\alpha_\\mathrm{in}$, m = 1\nsubsurface (TSS+BSS)", (-0.4, 0.65), 0.2, 0.1),
        ("a_in_bulk_m1", "$\\alpha_\\mathrm{in}$, m = 1\nbulk", (-0.4, 0.65), 0.2, 0.1)],
    "fig_SD4_alpha_m2": [
        ("a_in_surf_m2", "$\\alpha_\\mathrm{in}$, m = 2\nsurface (TS+BS)", (-0.6, 0.5), 0.2, 0.1),
        ("a_in_sub_m2", "$\\alpha_\\mathrm{in}$, m = 2\nsubsurface (TSS+BSS)", (-0.6, 0.5), 0.2, 0.1),
        ("a_in_bulk_m2", "$\\alpha_\\mathrm{in}$, m = 2\nbulk", (-0.6, 0.5), 0.2, 0.1)],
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
assert d.groupby("series").size().eq(150).all()


def xpos(facet, o, sid, x):
    """묶음 g · Ir 순서 i → x = 3g + i (모든 조성 칸 등간격, 묶음 경계는 칸 사이 가운데)."""
    for g, (go, gs, _) in enumerate(GROUPS[facet]):
        if go == o and (gs is None or gs == sid):
            return 3 * g + IR.index(round(x, 2))
    raise KeyError((facet, o, sid))


d["x"] = [xpos(*k) for k in d[["facet", "o_condition", "surf_id", "x_Ir_nominal"]].itertuples(index=False)]
OUTDIR.mkdir(exist_ok=True)

for name, rows in FIGS.items():
    fig, axes = plt.subplots(len(rows), 3, figsize=(16, 2.6 * len(rows) + 0.6), sharey="row",
                             gridspec_kw={"width_ratios": [3, 3, 4]}, constrained_layout=True)   # 칸 수 9 : 9 : 12 → 칸 폭 같음
    skipped = 0
    for i, (series, ylabel, ylim, ymaj, ymin) in enumerate(rows):
        for j, fc in enumerate(FACETS):
            ax = axes[i, j]
            g = d[(d.series == series) & (d.facet == fc)]
            skipped += g["mean"].isna().sum()
            ax.axhline(0, color=GRID, lw=0.9, ls="--", zorder=0)
            for b in range(1, len(GROUPS[fc])):
                ax.axvline(3 * b - 0.5, color=GRID, lw=0.6, zorder=0)
            for rid, (col, mk) in RUNS.items():
                r = g[(g.run_id == rid) & g["mean"].notna()]
                for hollow, rr in r.groupby(r.valid_fraction < VALID_MIN):
                    ax.scatter(rr.x + DX[rid], rr["mean"], marker=mk, s=26, lw=1.0, zorder=3,
                               facecolor="white" if hollow else col, edgecolor=col)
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
    handles = [Line2D([], [], ls="", marker=mk, color=col, markersize=6, label=rid) for rid, (col, mk) in RUNS.items()]
    if name.startswith("fig_SD3") or name.startswith("fig_SD4"):
        handles.append(Line2D([], [], ls="", marker="o", markerfacecolor="white", markeredgecolor="#4d4d4d",
                              markersize=6, label=f"open: valid fraction < {VALID_MIN}"))
    fig.legend(handles=handles, loc="outside upper center", ncol=len(handles))
    for ext in ("png", "pdf"):
        fig.savefig(OUTDIR / f"{name}.{ext}")
    plt.close(fig)
    print(f"{name}: 값이 없어 빠진 run {skipped}개")
print(f"→ {OUTDIR}")
