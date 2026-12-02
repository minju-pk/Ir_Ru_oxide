# Ir–Ru 혼합 산화물 slab — 원자 배열 descriptor (spec v2)

Ir–Ru 혼합 산화물 slab 30구조(Monte Carlo swap, 800 K)의 Ir/Ru 배열을
descriptor 정의(2026-08-27, spec v2)에 따라 정량화한 코드와 결과입니다.

**2026-12 업데이트**: 150구조(30조건 × 시작 구조 5개) MC 결과를 같은 정의로 계산하고,
조건마다 run 5개를 하나로 합친 대표값 (A) · (B)와 층 사이 배열(3D α)을 추가했습니다 → "150구조" 절.

| 범주 | descriptor | 상태 |
|---|---|---|
| 깊이별 조성 | x_region(TS/BS/TSS/BSS/bulk) · x_layer · S_surf(avg) · S_sub(avg) · A_tb · G* | 완료 |
| 단거리 ordering | α_in(region × shell) · α_out(layer-pair × shell) | 완료 |
| Domain morphology | D_Ir · D_Ru · n_cluster · H · I_R · P (k=4 면내 그래프) | 완료 |
| 층 사이 배열 | 3D α — bulk(m = 1 · 2) · 표면–차표면(m = 2) | 추가 |
| 국소 기하 | structure-level SOAP (relaxation 전/후) | 보류 |

## 결과 — 그림과 그림 데이터

### 150구조

대표 descriptor(S_surf(avg) · S_sub(avg) · A_tb · G* · α_in 표면 · 차표면 · bulk)와 3D α. (A) · (B) · 3D α의 뜻은 아래 "150구조" 절.

- 그림 (PNG·PDF) — 번호 1–4 = S_surf · S_sub / |A_tb| · G* / α_in m = 1 / α_in m = 2 (α는 표면 · 차표면 · bulk 행)
  - `v2/plot_150/figures/fig_SD{1..4}` — 시작 구조 의존성: 조건마다 C01–C05 점 5개
  - `v2/plot_150/figures_ensemble/fig_EN{1..4}` — SD 그림 + 조건 대표값 (A) 검정 · (B) 빨강
  - `v2/plot_150/figures_ensemble_two_point/fig_T{1..4}` — (A) · (B)만
  - `v2/feedback_20261103/3d_alpha/figures/fig_A3D_150` — 3D α (EN 형식)
- 그림에 찍힌 값: `v2/plot_150/run_means.csv`(run별) · `ensemble_means.csv`(조건별 (A) · (B)),
  3D α는 `v2/feedback_20261103/3d_alpha/alpha3d_150_runs.csv` · `_ensemble.csv`. 열 설명은 "사용 방법" 4
- 집계: run마다 MC 601–1100 점유 스텝 가중 평균 → 조건마다 (A) · (B). 오차막대 = run 간 SD. 속 빈 마커 = 유효 비율 < 0.5
- 보조 지표(x_layer · α_out · domain morphology)는 `results_150/`에 프레임별로 계산되어 있지만 run별 집계 · 그림은 하지 않았습니다

### 30구조

- 그림: `v2/plot/figures_v2_report/` (17장, PNG·PDF) — 항목별 폴더 `01_Depth_composition` · `02_SRO` · `03_Domain_morphology`
- 그림에 찍힌 모든 점의 값: `v2/plot/figure_data_v2_report/`
  — 평균·SD와 함께 **valid_fraction**(값이 정의된 비율)과 **single_atom_share**
  (소수 원자 1개라 α=0·D=1·H=0으로 고정된 비율)를 함께 실었습니다. 열 설명은 그 폴더의 README.
- 집계: MC 601–1100 스텝, 점유 스텝 가중 평균. 오차막대 = 스텝 간 SD(평균의 오차 아님)

## 피드백 반영 (2026-11-03 미팅)

2026-10-06 미팅에서 받은 피드백 3가지를 반영했습니다. 다시 계산하지 않고 `results/`의 값을 다시 집계했습니다.

| 피드백 | 반영 | 위치 |
|---|---|---|
| descriptor가 너무 많다 | 대표 descriptor 8개를 정함 (아래) | — |
| 한 구조가 시간에 따라 어떻게 달라지는지 보일 것 (601–1100 평균이 구조를 대표하지 않을 수 있다) | 대표 8개 + energy의 MC step에 따른 변화 (100 step 블록 평균) | `v2/feedback_20261006/02_timeseries/` |
| 그림 하나에 여러 정보 (구조 하나 = 점 하나) | 대표값 2D 지도 | `v2/feedback_20261006/03_summary_map/` |

**대표 descriptor 8개**: S_surf(avg) · S_sub(avg) · A_tb · G* · α_in (m = 1, 2) × 표면 · 내부.
나머지(x_region · x_layer · α_out · domain morphology)는 구조를 설명하는 보조지표입니다.
α_in 표면은 TS · BS 층을 한 region으로 묶어 1 − Σ|E|f_obs / Σ|E|f_0 로 계산합니다(두 표면 α의 단순 평균이 아님).

**오차막대는 그림마다 뜻이 다릅니다**

| 그림 | 오차막대 | 뜻 |
|---|---|---|
| `v2/plot/figures_v2_report/` | 스텝 간 SD | MC 동안 값이 얼마나 출렁였나 |
| `v2/feedback_20261006/03_summary_map/` | block SE | 601–1100 평균을 얼마나 믿을 수 있나 (하한) |
| `v2/plot_150/` · `v2/feedback_20261103/3d_alpha/figures/` | run 간 SD | 같은 조건에서 시작 구조에 따라 얼마나 갈리나 |

실행 방법은 아래 "사용 방법", 파일 설명 · 그림 읽는 법은 각 폴더의 README에 있습니다.

## 150구조 (2026-12 업데이트)

30조건 × 시작 구조 5개(C01–C05) = 150 run. C01–C05는 대표 descriptor를 일부러 다르게 만든 시작 구조입니다.
계산 정의 · 설정은 30구조와 같습니다(`run_descriptors_v2.py`의 `PARAMS` · `SRO_PARAMS` · `DOMAIN_PARAMS`를 그대로 씀).

### 조건 대표값 — 두 가지

| | (A) run 앙상블 평균 | (B) Boltzmann 가중 |
|---|---|---|
| 값 | run마다 MC 601–1100 점유 step 가중 평균 → 5 run 평균 | 5 run의 수락 구조 전부(step 1–1100)를 중복 제거 후 p ∝ exp[−(E − E_min)/kT], **T = 800 K** |
| 오차 | run 간 SD (`A_sd`, 그림 막대) · SD/√n (`A_se`) | 없음 — 대신 `B_top_run_share`(가장 큰 run 하나의 몫) |
| 뜻 | 독립 run 5개의 평균 | 찾은 구조들의 800 K Boltzmann 평균 — 에너지가 가장 낮은 소수의 구조가 값을 정함 (가장 큰 run 하나의 몫 중앙값 0.98) |

- (B)는 Wulff 분석(`compare_ensembles.py`)과 같은 식이고, 온도만 MC 온도(800 K)로 바꿨습니다.
  중복 제거는 같은 occupation 해시 안에서 에너지 차 ≤ 0.005 eV (좌표 비교 없음)
- (111) S1 · S2 stoich는 합치지 않고 따로 둡니다(30조건)
- 어느 쪽을 대표값으로 할지는 정하지 않았습니다 — 그림에 둘 다 찍습니다

### 3D α — 층을 나누지 않은 α

α_in은 같은 층 안 pair만 세서 층 사이 배열을 보지 못합니다. 3D α는 O를 공유하는 금속 이웃을 **층과 무관하게** 셉니다.

- m = 1 = 3.15 Å (팔면체 모서리 공유) · m = 2 = 3.57 Å (꼭짓점 공유) — 세 facet의 bulk 원자가 같은 이웃 10개(2 + 8)를 봅니다
- 기준값 f_0는 pair마다 스펙 그대로(같은 층 = f_0,in · 다른 층 = f_0,out) → 깊이 편석은 빠지고 배열만 남습니다
- 계열: `bulk_m1` · `bulk_m2` (두 원자 모두 bulk) — 그중 같은 층 pair만 `bulk_in_m*`, 다른 층 pair만 `bulk_out_m*` ·
  `ss_m2` (TS–TSS ∪ BS–BSS). 표면–차표면 m = 1 pair는 세 facet 모두 없습니다
- (111)은 지금 층 정의(21면) 기준 region입니다

## 구조

```
v2/
├── descriptors_v2/          계산 모듈 (regions · depth · sro · domain)
├── run_descriptors_v2.py    30케이스 배치 실행
├── run_descriptors_150.py   MC run 여러 개 배치 실행 — 30구조 폴더에도 돌아가며 run_descriptors_v2.py와 같은 결과 (SRO 표만 두 파일로 나뉨)
├── measure_shells.py · measure_domain_graph.py   껍질 거리 · k=4 그래프 실측
├── verify_sro.py · verify_domain.py              검증
├── results/run_params.json  30구조 실행 설정 (CSV 본체는 미포함)
├── results_150/run_params.json   150구조 실행 설정 (CSV 본체는 미포함)
├── plot/                    30구조 그림 · 그림 데이터 · 생성 스크립트
├── plot_150/                150구조 run별 · 조건별 집계와 그림
├── feedback_20261006/       2026-10-06 미팅 피드백 반영 (02_timeseries · 03_summary_map)
└── feedback_20261103/3d_alpha/   2026-11-03 미팅 피드백 — 층 사이 배열 (3D α)
```

## 데이터 (저장소 미포함)

MC 궤적(약 14 GB)은 올리지 않았습니다. 재실행하려면 다음 위치에 둡니다:
`Ir_Ru_oxide/correct/MC_final_30cases_20260806/mc_runs/`

중간 산출물 CSV(최대 370 MB)도 미포함 — `run_descriptors_v2.py`로 다시 만들 수 있습니다(약 70초).

150구조 MC 결과(약 23 GB)는 `Ir_Ru_oxide/MC_150cases_20261027/`에 둡니다(`<facet>_<S번호>_<O조건>_Ir<조성>/C01–C05/`).
중간 산출물 `results_150/`(약 555 MB)도 미포함 — `run_descriptors_150.py`로 다시 만들 수 있습니다(약 7분).

## 사용 방법

### 1. 설치

```bash
pip install -r requirements.txt     # Python 3.12에서 확인
```

### 2. 30구조 — MC 결과 전체를 한 번에 계산

입력은 케이스마다 폴더 하나입니다.

```
Ir_Ru_oxide/correct/MC_final_30cases_20260806/mc_runs/
└── ir_ru_sqs_x0p25_111_S0_Orich_dO+32_N_1040_normalz/   폴더명에서 조성·facet·O 조건을 읽음
    ├── surface.xyz                                      초기 slab — 층 라벨 · 이웃 목록을 여기서 한 번 정함
    └── run_*/
        ├── accepted_states.xyz                          수락된 MC 프레임
        └── results_every_step.json                      스텝 기록 — 프레임별 점유 스텝 구간
```

```bash
cd v2
python run_descriptors_v2.py        # descriptor 계산 → results/ (약 70초)
python verify_sro.py                # α 검증 6건
python verify_domain.py             # domain 검증 6건
python plot/plot_v2_report.py       # 그림
python plot/export_figure_data.py   # 그림 데이터 표 — 다시 만들려면 plot/figure_data_v2_report/의 CSV 2개를 옮기거나 지운 뒤 실행
```

피드백 반영 결과 (위에서 만든 `results/`를 씁니다):

```bash
cd v2/feedback_20261006/02_timeseries
python build_timeseries.py          # 블록 평균 · 601–1100 평균의 오차 → block_means.csv · block_se.csv
python plot_timeseries.py           # 시간 변화 그림 (facet별 3패널)
python plot_F1_grid.py              # 시간 변화 그림 (3×3 판)
cd ../03_summary_map
python plot_summary_pairmap.py      # 요약 지도 C
python plot_summary_map.py          # 요약 지도 B1
```

출력 폴더에 결과가 이미 있으면 덮어쓰지 않고 멈춥니다.
폴더명 형식이 다르면 그 케이스는 건너뜁니다(`run_descriptors_v2.py`의 `CASE_RE`).
전제: 원소는 Ir/Ru, vacuum 축이 하나인 slab, 원자층 4개 이상(위·아래에 표면 + 차표면).
`accepted_states.xyz`의 cation 순서가 `surface.xyz`와 같아야 합니다 — 원자 index를 site로 쓰며, 코드가 이를 검사하지 않습니다.

### 3. 150구조 — MC 결과 전체를 한 번에 계산

입력은 조건 폴더 아래 run 폴더(C01–C05)입니다. `accepted_states.xyz`와 `results_every_step.json`이 함께 있는 폴더를 모두 run으로 찾고,
폴더명은 라벨(`case_id` · `run_id`)로만 씁니다.

```
Ir_Ru_oxide/MC_150cases_20261027/
└── 111_S1_stoich_Ir50/                 조건 (facet_S번호_O조건_Ir조성)
    └── C01/ … C05/                     시작 구조별 run
        ├── initial_structure.xyz       기준 구조 — 층 라벨 · 이웃 목록을 여기서 한 번 정함 (없으면 상위 폴더의 surface.xyz)
        ├── accepted_states.xyz
        └── results_every_step.json
```

```bash
cd v2
python run_descriptors_150.py ../Ir_Ru_oxide/MC_150cases_20261027   # descriptor 계산 → results_150/ (약 7분)
cd plot_150
python aggregate_runs.py            # run별 601–1100 평균 → run_means.csv
python ensemble_means.py            # 조건별 (A) · (B) → ensemble_means.csv
python plot_start_dependence.py     # 그림 SD
python plot_ensemble_overlay.py     # 그림 EN
python plot_ensemble_two_point.py   # 그림 T
cd ../feedback_20261103/3d_alpha
python alpha3d_150.py               # 3D α → alpha3d_150_runs.csv · alpha3d_150_ensemble.csv
python plot_alpha3d_150.py          # 그림 A3D
```

결과 파일이 이미 있으면 멈춥니다 — 저장소에 있는 CSV · 그림을 옮기거나 지운 뒤 실행합니다.
스크립트마다 검증(assert)이 있고 통과해야 결과를 씁니다. `aggregate_runs.py`는 30구조 `results/`가 있으면
같은 함수로 그것도 집계해 지난 발표 값(`block_se.csv`)과 대조하고, 없으면 그 검증만 건너뜁니다.

### 4. 출력 파일

**30구조 `results/`**

| 파일 | 한 행 | 주요 칼럼 |
|---|---|---|
| `per_frame.csv` | 프레임 1개 | 깊이별 조성 `x_{TS,BS,TSS,BSS}` `S_surf_avg` `S_sub_avg` `A_tb` `G_star` · domain `D_{Ir,Ru}_{R}` `ncl_` `H_` `Pa_` `Pb_` `Pany_` `I_{R}` · 점유 스텝 `step_from` `step_to` |
| `layer_profile.csv` | (프레임, 층) | `x` = 그 층의 Ir 비율 (`layer` 0 = 좌표가 가장 작은 층) |
| `sro_long.csv` | (프레임, 껍질) | `quantity` = `alpha_in` / `alpha_in_region` / `alpha_out` · `m` · `shell_r`(Å) · `alpha` · `valid` · `in_spec` |
| `shell_pairs.csv` | (케이스, 껍질) | 껍질 거리 · pair 수 (프레임 무관) |
| `domain_layer.csv` | (프레임, 층, 원소) | `max_cluster` `n_cluster` `P_a` `P_b` |
| `domain_graph.csv` | (케이스, 층) | k=4 그래프의 간선 수 · degree (프레임 무관) |

**150구조 `results_150/`** — 위와 같고 다음만 다릅니다.
- `sro_long.csv` 대신 `sro_region.csv`(`alpha_in_region` 행) + `sro_layer.csv.gz`(층별 `alpha_in` · `alpha_out` 행) — 합치면 같은 열 · 내용
- `per_frame.csv`에 `E_A_after_step_eV`(MC 에너지) · `occ_sha256`(Ir 0 · Ru 1 · O 2 바이트의 sha256) · `n_O` · `dO_actual` 열 추가

**150구조 집계 `v2/plot_150/` · `v2/feedback_20261103/3d_alpha/`**

| 파일 | 한 행 | 주요 칼럼 |
|---|---|---|
| `run_means.csv` | (run, 계열) | `mean` · `valid_fraction` · `n_frames` |
| `ensemble_means.csv` | (조건, 계열) | `A_mean` · `A_sd` · `A_se` · `A_valid_fraction` · `B_mean` · `B_valid_weight` · `B_neff` · `B_top_run` · `B_top_run_share` · `B_n_unique` |
| `alpha3d_150_runs.csv` · `alpha3d_150_ensemble.csv` | 위 두 표와 같은 형식 | + `n_pairs` |

계열 = `S_surf_avg` · `S_sub_avg` · `A_tb`(run 표에만) · `A_tb_abs` · `G_star` · `a_in_{surf,sub,bulk}_m{1,2}` (surf = TS ∪ BS, sub = TSS ∪ BSS),
3D α는 `bulk_m*` · `bulk_in_m*` · `bulk_out_m*` · `ss_m2`.

**평균 낼 때**: MC에서 거부된 스텝 동안에는 직전 구조가 유지되므로 프레임을 같은 무게로 평균하면 안 됩니다.
점유 스텝 수로 가중합니다.

```python
lo, hi = 601, 1100                                   # 평형 구간
w = (np.minimum(pf.step_to, hi) - np.maximum(pf.step_from, lo) + 1).clip(lower=0)
```

**주의**: `alpha`는 한 원소로만 된 층에서 정의되지 않아 NaN입니다(`valid == False`) — 행을 지우지 않으므로
`valid.mean()`이 유효 비율입니다. `sro_long.csv`는 370 MB라 `usecols`로 열을 골라 읽고,
`facet`은 `dtype={'facet': str}`로 읽어야 `'111'` 비교가 됩니다.

## 검증 요약

| 범주 | 손계산 | 외부 대조 | 그 밖에 |
|---|---|---|---|
| 깊이별 조성 | (100)·(111) 각 1프레임, 전 항목 일치 | MC 산출물에 포함된 region·층 조성 표와 일치, top/bottom 방향 30/30 | 항등식 9종, 21,820 프레임 전부 |
| α_in / α_out | (100)·(111) 6항목 일치 | MC 산출물에 포함된 SRO 표(`analysis_*/sro_*_table.csv`)와 이종 pair 비율 30/30 일치 (최대오차 1e-16) | Warren–Cowley 항등식 · 인공 배열 부호 |
| Domain | D·H·I_R 손계산 일치, P는 다른 알고리즘(복제 셀)으로 대조 | 대응하는 표가 없음 → 독립 재구현(간선 집합 재구성)으로 대체 | 항등식 · 결측 규약 |

## 스펙과 다르게 / 추가로 계산한 것

- (111) 면내 2번째 껍질(6.41 Å)이 스펙 상한 6.0 Å 밖 → 상한 6.6 Å으로 변경
- (111)의 최근접 결합(3.15 Å)이 두 층 건너(Δlayer=2) → α_out을 Δlayer 1–3까지 계산.
  스펙 그대로의 값은 `sro_long.csv`의 `in_spec == True`
- (110)은 k=4의 4번째 이웃이 4중 동률 → 동률을 모두 포함(이웃 6개)

## 참고

- descriptor 정의 문서(2026-08-27)는 저장소에 포함하지 않았습니다.
- 환경: Python 3.12.13 · numpy 2.5.1 · pandas 3.0.5 · ase 3.29.0 · scipy 1.18.0 · matplotlib 3.11.1 · SciencePlots 2.2.2
