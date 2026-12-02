#!/usr/bin/env python3
"""
3D α (층을 나누지 않는 α) 150구조 그림 — plot_150/plot_ensemble_overlay.py(EN1–EN4)와 같은 형식.

  행    bulk m = 1 (3.15 Å, 모서리 공유) · bulk m = 2 (3.57 Å, 꼭짓점 공유) · 표면–차표면 m = 2 (TS–TSS ∪ BS–BSS)
  칸 왼쪽  연한 점 5개 = C01–C05 의 601–1100 평균 (alpha3d_150_runs.csv, EN 그림과 같은 색 · 마커)
  칸 오른쪽 검정 점    = (A) 5 run 평균 ± run 간 SD
           빨강 점    = (B) Boltzmann 800 K
속 빈 마커 = 유효 비율 < 0.5 — 연한 점 valid_fraction · 검정 A_valid_fraction · 빨강 B_valid_weight. 값이 없으면 찍지 않는다.
세 행 모두 같은 y 범위 — bulk와 표면–차표면의 크기를 바로 비교하도록.

입력 : alpha3d_150_runs.csv · alpha3d_150_ensemble.csv
출력 : figures/fig_A3D_150.png · .pdf. 있으면 멈춘다.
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
NAME = "fig_A3D_150"
FACETS = ("100", "110", "111")
GROUPS = {"100": [("Orich", None, "O-rich"), ("stoich", None, "Stoich"), ("Opoor", None, "O-poor")],
          "111": [("Orich", None, "O-rich"), ("stoich", "S1", "S1"), ("stoich", "S2", "S2"), ("Opoor", None, "O-poor")]}
GROUPS["110"] = GROUPS["100"]
IR = (0.25, 0.50, 0.75)
RUNS = {"C01": ("#1f77b4", "o"), "C02": ("#d95f02", "s"), "C03": ("#1b9e77", "^"),
        "C04": ("#9467bd", "D"), "C05": ("#4d4d4d", "P")}            # EN 그림과 같은 짝
DX = dict(zip(RUNS, (-0.30, -0.22, -0.14, -0.06, 0.02)))          # 연한 점 = 칸 왼쪽
XA, XB = 0.14, 0.26                                               # (A) · (B) = 칸 오른쪽
CA, CB = "black", "#c0392b"
LIGHT = 0.3
VALID_MIN = 0.5
GRID = "#bdbcb8"

# ── 행 (계열, y 라벨, YLIM, Y_MAJOR, Y_MINOR) — 숫자만 바꾸면 그 행만 바뀜 ──
ROWS = [
    ("bulk_m1", "3D $\\alpha$, m = 1 (3.15 Å)\nbulk", (-0.3, 0.3), 0.1, 0.05),
    ("bulk_m2", "3D $\\alpha$, m = 2 (3.57 Å)\nbulk", (-0.3, 0.3), 0.1, 0.05),
    ("ss_m2", "3D $\\alpha$, m = 2 (3.57 Å)\nsurface–subsurface", (-0.3, 0.3), 0.1, 0.05),
]

if (OUTDIR / f"{NAME}.png").exists() or (OUTDIR / f"{NAME}.pdf").exists():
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

d = pd.read_csv(HERE / "alpha3d_150_runs.csv", dtype={"facet": str, "surf_id": str})
e = pd.read_csv(HERE / "alpha3d_150_ensemble.csv", dtype={"facet": str, "surf_id": str})
assert len(e) == 210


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


fig, axes = plt.subplots(len(ROWS), 3, figsize=(16, 2.6 * len(ROWS) + 0.6), sharey="row",
                         gridspec_kw={"width_ratios": [3, 3, 4]}, constrained_layout=True)   # 칸 수 9 : 9 : 12 → 칸 폭 같음
outside = []
for i, (series, ylabel, ylim, ymaj, ymin) in enumerate(ROWS):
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
        vals = pd.concat([g["mean"], a.A_mean - a.A_sd.fillna(0), a.A_mean + a.A_sd.fillna(0), b_.B_mean])
        outside += [f"{series} ({fc}) {v:+.3f}" for v in vals if not ylim[0] <= v <= ylim[1]]
        ax.set_xlim(-0.5, 3 * len(GROUPS[fc]) - 0.5)
        ax.set_xticks(range(3 * len(GROUPS[fc])))
        ax.set_xticklabels(["25", "50", "75"] * len(GROUPS[fc]) if i == len(ROWS) - 1 else [])
        ax.xaxis.set_minor_locator(ticker.NullLocator())
        ax.tick_params(axis="x", top=False)
        if i == 0:
            ax.set_title(f"({fc})")
        if i == len(ROWS) - 1:      # Ir 눈금 아래 O 조건 묶음, 그 아래 "Ir (%)"
            sec = ax.secondary_xaxis("bottom")
            sec.set_xticks([3 * g_ + 1 for g_ in range(len(GROUPS[fc]))], [lab for _, _, lab in GROUPS[fc]])
            sec.tick_params(axis="x", length=0, pad=16, top=False)
            sec.xaxis.set_minor_locator(ticker.NullLocator())
            sec.set_xlabel("Ir (%)")
        if j == 0:
            ax.set_ylabel(ylabel)
        # ── 축 범위 · 눈금 (ROWS 표의 숫자) ──
        ax.set_ylim(*ylim)
        ax.yaxis.set_major_locator(ticker.MultipleLocator(ymaj))
        ax.yaxis.set_minor_locator(ticker.MultipleLocator(ymin))
handles = [Line2D([], [], ls="", marker=mk, color=col, alpha=LIGHT + 0.1, markersize=6, label=rid) for rid, (col, mk) in RUNS.items()]
handles += [Line2D([], [], ls="-", marker="o", color=CA, markersize=6, label="5-run mean ± SD"),
            Line2D([], [], ls="", marker="o", color=CB, markersize=6, label="Boltzmann (800 K)"),
            Line2D([], [], ls="", marker="o", markerfacecolor="white", markeredgecolor="#4d4d4d",
                   markersize=6, label=f"open: valid fraction < {VALID_MIN}")]
fig.legend(handles=handles, loc="outside upper center", ncol=len(handles))
for ext in ("png", "pdf"):
    fig.savefig(OUTDIR / f"{NAME}.{ext}")
plt.close(fig)
print(f"{NAME}: y 범위 밖 {len(outside)}개" + (f" — {outside}" if outside else ""))
print(f"→ {OUTDIR}")
