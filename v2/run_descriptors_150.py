#!/usr/bin/env python3
"""
MC run 여러 개(조건 × 초기구조)에 descriptors_v2를 적용해 "run × 프레임 × descriptor" 표를 만든다.
계산 정의 · 설정은 run_descriptors_v2.py와 같다 (PARAMS · SRO_PARAMS · DOMAIN_PARAMS를 그대로 불러온다).

실행 : python run_descriptors_150.py <MC 결과 폴더> [--out <출력 폴더>]   (기본 출력 = 이 파일 옆 results_150/)

입력 : <MC 결과 폴더> 아래에서 accepted_states.xyz · results_every_step.json이 함께 있는 폴더를 모두 run으로 찾는다.
  기준 구조 = 그 폴더의 initial_structure.xyz, 없으면 상위 폴더의 surface.xyz.
  run 폴더명 · 상위 폴더명은 라벨(run_id · case_id)로만 쓴다. facet · S 번호 · O 조건 · 조성은 이름에서 읽어 보고,
  못 읽으면 빈칸으로 두고 계산은 그대로 한다. 원자 수 · 실제 조성 · O 과잉은 구조에서 센다.
출력 : <출력 폴더>/
  per_frame.csv        프레임 = 한 행. 깊이별 조성 · region 수준 domain · step · 에너지 · occupation 해시
  layer_profile.csv    (run, 프레임, 층) = 한 행. x_layer
  sro_region.csv       (run, 프레임, region, m) = 한 행. alpha_in_region
  sro_layer.csv.gz     (run, 프레임, entry) = 한 행. 층별 alpha_in · 층 쌍 alpha_out
                       (두 파일을 이어 붙이면 run_descriptors_v2.py의 sro_long.csv와 같은 내용)
  shell_pairs.csv      run의 껍질 pair 목록
  domain_layer.csv     (run, 프레임, 층, 원소) = 한 행. 층별 덩어리 · percolation
  domain_graph.csv     run의 domain graph (층별)
  run_params.json      실행 설정

층 라벨 · region · 껍질 pair 목록 · domain graph는 기준 구조에서 한 번 정해 그 run의 모든 프레임에 고정한다.
출력 폴더에 결과가 있으면 덮어쓰지 않고 멈춘다.
"""
import argparse
import gzip
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from ase.io import iread, read

HERE = Path(__file__).resolve().parent   # v2/
sys.path.insert(0, str(HERE))
from descriptors_v2.depth import compute_depth_frames  # noqa: E402
from descriptors_v2.regions import compute_layer_id, get_regions, find_vacuum_axis  # noqa: E402
from descriptors_v2.sro import build_shell_pairs, compute_alpha_frames, layer_region_map  # noqa: E402
from descriptors_v2.domain import build_domain_graph, compute_domain_frames  # noqa: E402
from run_descriptors_v2 import (PARAMS, SRO_PARAMS, DOMAIN_PARAMS, CASE_RE,  # noqa: E402
                                build_sro_tables, build_domain_tables)

# 새 데이터 폴더명 (예: 111_S2_stoich_Ir50). 기존 데이터는 run_descriptors_v2.CASE_RE
NEW_CASE_RE = re.compile(
    r"(?P<facet>\d{3})_(?P<surf_id>S\d+)_(?P<o_condition>[A-Za-z]+)_Ir(?P<x>\d+)$")

# 협업 연구실 occupation_sha256과 같은 규칙: 원자 순서대로 Ir = 0 · Ru = 1 · O = 2 바이트의 sha256
OCC_CODE = {"Ir": 0, "Ru": 1, "O": 2}

OUT_FILES = ("per_frame.csv", "layer_profile.csv", "sro_region.csv", "sro_layer.csv.gz",
             "shell_pairs.csv", "domain_layer.csv", "domain_graph.csv", "run_params.json")


def parse_labels(case_name):
    """폴더명 -> facet · S 번호 · O 조건 · 명목 조성. 못 읽으면 빈칸."""
    m = NEW_CASE_RE.search(case_name) or CASE_RE.search(case_name)
    if m is None:
        return dict(facet="", surf_id="", o_condition="", x_Ir_nominal=np.nan)
    return dict(facet=m.group("facet"), surf_id=m.group("surf_id"),
                o_condition=m.group("o_condition"), x_Ir_nominal=int(m.group("x")) / 100.0)


def find_runs(mc_dir):
    """accepted_states.xyz와 results_every_step.json이 함께 있는 폴더 = run."""
    return sorted(p.parent for p in mc_dir.rglob("results_every_step.json")
                  if (p.parent / "accepted_states.xyz").exists())


def reference_path(run_dir):
    for path in (run_dir / "initial_structure.xyz", run_dir.parent / "surface.xyz"):
        if path.exists():
            return path
    raise FileNotFoundError(f"기준 구조 없음 (initial_structure.xyz · ../surface.xyz): {run_dir}")


def load_accepted(run_dir):
    """수락된 프레임마다 (global_step, stage, step_from, step_to, E_A_after_step_eV).

    step_from ~ step_to = 그 구조가 점유한 MC 스텝 구간 (다음 수락 직전까지, 마지막은 런 끝까지).
    """
    records = json.load(open(run_dir / "results_every_step.json"))["records"]
    accepted = [r for r in records if r["accepted"]]
    last_step = max(r["global_step"] for r in records)
    steps = [r["global_step"] for r in accepted]
    step_to = [s - 1 for s in steps[1:]] + [last_step]
    return pd.DataFrame({
        "global_step": steps,
        "stage": [r["stage"] for r in accepted],
        "step_from": steps,
        "step_to": step_to,
        "E_json": [r["E_A_after_step_eV"] for r in accepted],
    })


def process_run(run_dir):
    case_name, run_id = run_dir.parent.name, run_dir.name
    labels = parse_labels(case_name)
    steps = load_accepted(run_dir)

    # 기준 구조에서 한 번 정해 모든 프레임에 고정
    ref_path = reference_path(run_dir)
    ref = read(str(ref_path))
    ref_cat = np.where(np.isin(ref.get_chemical_symbols(), PARAMS["cation_species"]))[0]
    ref_positions = ref.get_positions()[ref_cat]
    axis = find_vacuum_axis(ref, PARAMS["vacuum_gap_threshold"])
    layer_id = compute_layer_id(ref, ref_cat, PARAMS["vacuum_gap_threshold"],
                                PARAMS["layer_gap_threshold"])
    regions5 = get_regions(ref, layer_id, axis=axis, n_surf_layers=PARAMS["n_surf_layers"],
                           n_sub_layers=PARAMS["n_sub_layers"])
    layer_region = layer_region_map(layer_id, regions5)
    shells = build_shell_pairs(ref_positions, ref.cell, ref.pbc, layer_id, **SRO_PARAMS)
    domain_graph = build_domain_graph(ref_positions, ref.cell, ref.pbc, layer_id, axis,
                                      **DOMAIN_PARAMS)
    ref_symbols = np.array(ref.get_chemical_symbols())
    ref_is_O = ref_symbols == "O"

    # 프레임마다 메타데이터 · occupation만 읽는다
    rows, s_frames = [], []
    t0 = time.time()
    for i, atoms in enumerate(iread(str(run_dir / "accepted_states.xyz"), index=":")):
        symbols = np.array(atoms.get_chemical_symbols())
        # 원자 index = 자리. 원자 수 · O 위치(index)가 기준 구조와 같아야 한다
        if len(symbols) != len(ref_symbols) or not np.array_equal(symbols == "O", ref_is_O):
            raise ValueError(f"{case_name}/{run_id} 프레임 {i}: 원자 수 또는 O index가 기준 구조와 다름")
        n_ir = int((symbols == "Ir").sum())
        n_ru = int((symbols == "Ru").sum())
        n_o = int(ref_is_O.sum())
        occ = np.array([OCC_CODE[s] for s in symbols], dtype=np.uint8).tobytes()
        rows.append(dict(
            case_id=case_name, run_id=run_id, frame=i, **labels,
            n_atoms_actual=len(symbols), n_Ir=n_ir, n_Ru=n_ru, n_O=n_o,
            x_Ir_actual=n_ir / (n_ir + n_ru), dO_actual=n_o - 2 * (n_ir + n_ru),
            energy=float(atoms.get_potential_energy()),
            occ_sha256=hashlib.sha256(occ).hexdigest(),
        ))
        s_frames.append(symbols[ref_cat] == PARAMS["cation_species"][0])

    if len(rows) != len(steps):
        raise ValueError(f"{case_name}/{run_id}: 프레임 {len(rows)}개 ≠ 수락 기록 {len(steps)}개")
    df = pd.concat([pd.DataFrame(rows), steps], axis=1)
    e_err = float((df["energy"] - df["E_json"]).abs().max())
    if e_err > 1e-6:
        raise ValueError(f"{case_name}/{run_id}: 프레임 헤더 에너지 ≠ E_A_after_step_eV (최대 {e_err:.2e} eV)")
    df = df.rename(columns={"E_json": "E_A_after_step_eV"})

    s_arr = np.array(s_frames)
    frame_ids = np.arange(len(s_arr))

    # 깊이별 조성
    depth = compute_depth_frames(s_arr, layer_id, regions5)
    x_layer = depth.pop("x_layer")
    df["x_layer"] = [";".join(repr(float(v)) for v in xl) for xl in x_layer]
    for col, val in depth.items():
        df[col] = val
    n_layers = x_layer.shape[1]
    layer_df = pd.DataFrame({
        "case_id": case_name, "run_id": run_id,
        "frame": np.repeat(frame_ids, n_layers),
        "layer": np.tile(np.arange(n_layers), len(frame_ids)),
        "x": x_layer.ravel(),
    })

    # 단거리 ordering · domain morphology
    res = compute_alpha_frames(shells, s_arr, layer_id, layer_region=layer_region)
    sro_df, shell_df = build_sro_tables(case_name, run_id, frame_ids, shells, layer_region, res)
    shell_df.insert(1, "run_id", run_id)
    res_dom = compute_domain_frames(domain_graph, s_arr, layer_region)
    region_df, domain_layer_df, domain_graph_df = build_domain_tables(
        case_name, run_id, frame_ids, domain_graph, layer_region, res_dom)
    domain_graph_df.insert(1, "run_id", run_id)
    df = df.merge(region_df, on="frame", how="left")

    is_region = sro_df["quantity"] == "alpha_in_region"
    print(f"  {case_name:52s} {run_id:34s} {len(df):5d} frames "
          f"(adaptive {int((df.stage == 'adaptive').sum()):3d})  ref={ref_path.name:21s} "
          f"{time.time() - t0:5.1f}s")
    return dict(per_frame=df, layer_profile=layer_df,
                sro_region=sro_df[is_region], sro_layer=sro_df[~is_region],
                shell_pairs=shell_df, domain_layer=domain_layer_df, domain_graph=domain_graph_df)


def main():
    parser = argparse.ArgumentParser(description="MC run 여러 개에 descriptors_v2 적용")
    parser.add_argument("mc_dir", type=Path, help="MC 결과 폴더 (아래의 run 폴더를 모두 찾는다)")
    parser.add_argument("--out", type=Path, default=HERE / "results_150", help="출력 폴더")
    args = parser.parse_args()
    mc_dir, outdir = args.mc_dir.resolve(), args.out.resolve()

    existing = [f for f in OUT_FILES if (outdir / f).exists()]
    if existing:
        print(f"[중단] {outdir}에 이미 결과가 있다: {', '.join(existing)}\n"
              f"       덮어쓰지 않는다. 다시 만들려면 그 폴더를 옮기거나 지우고 실행할 것.")
        return 1
    run_dirs = find_runs(mc_dir)
    if not run_dirs:
        print(f"[중단] {mc_dir} 아래에 run 폴더(accepted_states.xyz + results_every_step.json)가 없다.")
        return 1

    outdir.mkdir(parents=True, exist_ok=True)
    print(f"run {len(run_dirs)}개 ({mc_dir})\n파라미터 {PARAMS}\n껍질 {SRO_PARAMS}\ndomain graph {DOMAIN_PARAMS}\n")

    # run마다 바로 이어 쓴다 (전체를 메모리에 모으지 않는다)
    tables = [f[:-len(".csv.gz")] if f.endswith(".gz") else f[:-len(".csv")] for f in OUT_FILES[:-1]]
    handles = {t: (gzip.open(outdir / f, "wt", compresslevel=6) if f.endswith(".gz")
                   else open(outdir / f, "w"))
               for t, f in zip(tables, OUT_FILES[:-1])}
    counts = dict.fromkeys(tables, 0)
    n_frames, n_adaptive, t0 = 0, 0, time.time()
    for run_dir in run_dirs:
        result = process_run(run_dir)
        for t in tables:
            result[t].to_csv(handles[t], index=False, header=counts[t] == 0)
            counts[t] += len(result[t])
        n_frames += len(result["per_frame"])
        n_adaptive += int((result["per_frame"].stage == "adaptive").sum())
    for h in handles.values():
        h.close()

    json.dump(dict(
        mc_dir=str(args.mc_dir), n_runs=len(run_dirs),   # 실행 인자 그대로 (서버 절대경로를 남기지 않음) n_frames=n_frames, n_adaptive_frames=n_adaptive,
        n_rows={t: counts[t] for t in tables},
        params={k: list(v) if isinstance(v, tuple) else v for k, v in PARAMS.items()},
        sro_params=SRO_PARAMS, domain_params=DOMAIN_PARAMS,
        generated_at=time.strftime("%Y-%m-%d %H:%M:%S"), module="descriptors_v2",
        note=("run 하나 = (case_id, run_id). 프레임 = accepted_states.xyz의 수락 프레임 전부(adaptive 포함). "
              "step_from ~ step_to = 그 프레임이 점유한 MC step 구간, energy = 프레임 헤더 에너지 = "
              "E_A_after_step_eV (1e-6 eV 이내 확인). occ_sha256 = 원자 순서대로 Ir 0 · Ru 1 · O 2 바이트의 sha256. "
              "sro_region.csv + sro_layer.csv.gz = run_descriptors_v2.py의 sro_long.csv와 같은 열 · 내용."),
    ), open(outdir / "run_params.json", "w"), indent=2, ensure_ascii=False)

    print(f"\n총 run {len(run_dirs)}개, 프레임 {n_frames} (adaptive {n_adaptive}), {time.time() - t0:.0f}s")
    for t, f in zip(tables, OUT_FILES[:-1]):
        print(f"  -> {outdir / f}  ({counts[t]}행)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
