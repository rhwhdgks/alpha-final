# 크립토·미국주식 무기한선물 캐리와 국채토큰 담보

크립토와 미국주식·ETF에서 현물 롱·무기한선물 숏 캐리를 운용한다. **동적 담보 제어·현금 버퍼·국채토큰(OES) 담보를 결합했을 때, 비용 후 수익, 자금 부족, 강제청산 위험이 어떻게 달라지는가?**

## 크립토 5종 동적 담보 제어 (`2024-04 ~ 2026-10` 본표본 · `5%` 버퍼 · 온레저 `$10M` & 계층 MMR)

크립토 5종(`BTC · ETH · SOL · XRP · DOGE`) 공통 자본 원장에 `Krestenko et al. (2026)`의 공표 위험예산(180일 마크 변동성 · 1.5배 스트레스 · 상단 청산예산 `0.1%` · 하단 경보 `3시간 · 0.01%`)을 추가 튜닝 없이 적용하고, 하단 위반 시 **현금 버퍼 보충 → 부족 시 현물 매도·숏 축소(24/7 자가충당 비상감액)**를 결합했다. 최종 학회 제출 기준은 완료된 직전 봉(`qvol_prev`, `vol_1h_prev`)만 사용하는 **엄격 인과 온레저 `$10M` 시장충격**(비상감액은 5분 유동성 `qvol_prev/12`를 생존 증거금에서 직접 차감)과 **`2026-12-10` 공개 바이낸스 USDT-M 계층 MMR 스냅샷**([binance_mmr_brackets_snapshot.json](data/manifests/binance_mmr_brackets_snapshot.json))을 전 기간에 적용한 결과다. 국채 금리는 전 구간 `max(DTB3 - 20bp, 0)` 프록시(실측 DeFiLlama `BUIDL_eth` 211일 중첩 구간 교차검증 포함) · OES 헤어컷 `2%` · 연 수탁비 `25bp`를 사용했다. 크립토 전용 **`5%` 현금 버퍼**는 실제 BUIDL 출시 전 구간(`2021-04 ~ 2024-03`, 사전 그리드 `1d_AlphaL` 1위)을 근거로 재선정했으며, 본표본 열람 후 재검토한 이력을 명시하고 `{0, 2, 5, 7.5, 10}%` 전체 민감도를 병기한다. [상세 실증 표·교차검증·부트스트랩](docs/executive_summary.md#크립토-5종-동적-담보-제어-krestenko-et-al-2026--oes--5-버퍼) · [재현 노트북](notebooks/04_crypto_dynamic_collateral_krestenko.ipynb)

| 본표본 (`2024-04 ~ 2026-10`, 2.59년 · `5%` 버퍼 · 패시브 프록시 `3.99%` · 온레저 `$10M` & 계층 MMR) | USDT 순수익 | OES 순수익 | 패시브 대비¹ | USDT 대비 | 온레저 MDD | 모형 청산 | 비상감액 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 고정 4배 (`Fixed_4x`) | 0.87% | 2.20% | -1.78%p | +1.33%p | -1.78% | 7건 | 0회 |
| 사전 고정 (`PriorWin_Fixed_Snapshot`, 실현 2.29배²) | 1.98% | 3.86% | -0.13%p | +1.88%p | -0.89% | 2건 | 0회 |
| `Krestenko_Fedwire_NoAlphaL` (하단 개입 없음) | 1.11% | 3.30% | -0.68%p | +2.19%p | -0.98% | 4건 | 0회 |
| `Krestenko_Fedwire_TopUpOnly` (현금 보충만) | 1.09% | 3.22% | -0.77%p | +2.13%p | -1.86% | 3건 | 0회 |
| **`Krestenko_Fedwire_AlphaL` (주력)** | **2.38%** | **4.13%** | **+0.14%p** | **+1.75%p** | **-0.24%** | **0건** | **19회** |
| `Krestenko_Fedwire_AlphaL_EmergLag1h` (2레그 감액만 +1h 지연) | 2.39% | 4.15% | +0.16%p | +1.76%p | -0.22% | 0건 | 17회 |
| `Krestenko_1d_AlphaL` (24시간 기준모형) | 1.72% | 3.47% | -0.51%p | +1.75%p | -1.93% | 1건 | 19회 |

¹ 패시브 대비 `+0.14%p`는 관측 차이이며, ² `PriorWin_Fixed_Snapshot`은 사전표본 평균 목표 약 `2.61배`를 본표본에 고정 적용해 실현 배율 `2.29배`를 기록했다.

- **핵심 통계 검정 (온레저 5일 Paired Block Bootstrap, 5,000회)**: 주력 `Krestenko_Fedwire_AlphaL`은 `Fixed_4x` 대비 본표본 연 **`+1.93%p`**(`[+0.53, +3.63]`) · 청산일 **`-7.0일`**(`[-13.0, -2.0]`), 사전 위기 스트레스(`2021-04 ~ 2024-03`, 3.00년) 연 **`+3.01%p`**(`[+0.72, +5.77]`) · 청산일 **`-24.0일`**(`[-35.0, -14.0]`)으로 수익과 청산일 모두 유의하게 개선했다. 비상감액 단독 증분(`AlphaL − TopUpOnly`)은 본표본 `+0.91%p`(`[-0.01, +2.31]`) · 청산일 `-3.0일`(`[-7.0, 0.0]`)로 두 구간 모두 0을 포함하나 위기 3일을 하나씩 제외(LOO)해도 3/3 양수(`+0.32~+0.79%p`, `-2일`)였고, 스트레스에서는 청산일 **`-6.0일`**(`[-11.0, -2.0]`) 감소가 유의했다. 다만 스트레스 구간에서 2레그 비상감액만 `+1h` 지연(`EmergLag1h`, 최초 `top_up` 즉시 · 재보충 기회 동일 통제)하면 `5.42% · 2건 → 3.03% · 4건`으로 악화돼 극한장 지연 민감도가 존재한다.
- **실측 `BUIDL_eth` 교차검증 & 버퍼·시기 분해**: DeFiLlama 실측 `BUIDL_eth` 일별 APY 중첩 구간(`2026-04-04 ~ 2026-10-31`, 211일, D+1 인과 지연, 온레저 `$10M` · 청산 0건)에서 `DTB3 - 20bp` 프록시와 실측 `BUIDL_eth`의 Full OES 25bp 누적수익 차이는 **`2.5bp`**(`1.459%` vs `1.434%`)였으며, 같은 펀딩 침체기 실측 기준 Full OES는 동일 25bp 수탁비 패시브(`1.821%`)보다 `-38.7bp` 낮았으나 무이자 USDT(`0.362%`) 대비 **`+107.2bp`**를 방어했다. 평면 `0.5%` MMR 사후 충격 기준 `{0, 2, 5, 7.5, 10}%` 버퍼 민감도와 `Era2/Era3` 시기 분해는 [상세 요약](docs/executive_summary.md#크립토-5종-동적-담보-제어-krestenko-et-al-2026--oes--5-버퍼)에 병기했다.

## 공통 자본으로 동시에 운용한 결과 (2026년 15종 주식+크립토 확장)

크립토 5종과 미국주식·ETF 10종의 현선물 캐리가 하나의 공통 자본에서 주문을 내도록 구현했다. 거래소 자유 현금 목표는 전체 NAV의 2%다. 2026년 5월 18일~11월 20일 미국 종가 기준 130세션 모의 성과(전 경로 청산 0건, 동일 주문 고정경로 BUIDL 대기+증거금 이자 적용)는 아래와 같다. [통합 원장 결과와 OES 민감도](docs/executive_summary.md#주문-시점의-공통-자본-원장)

| 운용 방식 (15종 공통 자본 · 2% 버퍼) | 무이자 캐리 | BUIDL 담보 캐리 (대기+증거금) | 전액 BUIDL 대비 | 양레그 회전 / 손익분기 추가비용 | 거절 / 청산 |
|---|---:|---:|---:|---:|---:|
| 전액 BUIDL 보유 (기준선) | — | 1.7408% | 기준 | — | — |
| 고정 4배 (`Fixed4`) | 2.3992% | 2.7629% | +1.0222%p | 26.56배 / 3.85bp | 47건 / 0건 |
| VolOnly (상한 4배) | 2.3865% | 2.7562% | +1.0154%p | 26.37배 / 3.85bp | 45건 / 0건 |
| 쏠림 조절 (`Crowding`) | 1.9809% | 2.3620% | +0.6212%p | 38.80배 / 1.60bp | 27건 / 0건 |

- **전략 비교**: 동일 주문·두 잔고 이자 경로의 5세션 Paired Block Bootstrap (10,000회)에서 `VolOnly − Fixed4 = −0.0068%p`(95% CI `[−0.0259, +0.0078]%p`)로 0을 포함해 두 정책 간 유의한 차이를 확인하지 못했다. `VolOnly − Crowding`은 `+0.3942%p`(`[+0.2733, +0.5064]%p`)로 관측 우위를 보였다(수수료 차이 `23.24bp` 포함).
- **담보 이자 원천 & 가정 OES 계약 민감도**: VolOnly 고정경로에서 대기자금과 납입 증거금 원금 이자는 각각 `4.42bp`와 `32.54bp`(합계 `36.97bp`, 증거금 비중 **88.03%**)다. 원장 내부에 가정한 기관 OES 조건(**헤어컷 2% · 연 수탁비 25bp**)을 직접 반영하면 VolOnly 수익은 **2.7299%**(무마찰 온레저 `2.7602%` 대비 `−3.03bp`, 동일 25bp 수탁비 차감 패시브 BUIDL `1.6114%` 대비 `+1.1185%p`, 청산 0건)였다. 반면 미국주식 무기한선물이 BUIDL 담보 적격에서 제외(주식 현금 증거금 · 헤어컷 0% · 이자 0%)되면 수익은 **2.4295%**(15종 OES 대비 `−30.05bp`)로 낮아진다. [3개 설계 간 담보 이자 연결표 및 OES 민감도](docs/executive_summary.md#온레저-oes-담보-계약헤어컷수탁비주식-적격성과-실행-시차-민감도)
- **실행 여유폭 & 모형별 손익분기 운용 규모(Capacity)**: VolOnly의 전액 BUIDL(`1.7408%`) 대비 추가수익 `1.0154%p`는 기존 수수료(48.86bp) 외에 양쪽 체결 명목당 평균 **3.851bp**의 추가 비용이 들면 소진된다. 관측 1시간 종가 거래대금(제곱근 시장충격 $Y=0.5\text{–}0.7$, 현물 0bp)과 표본 외 야간 L2 호가창 단일 스위프(`2026-12-08T08:33Z`)로 추정한 균등 15% 상한 전략의 손익분기 운용 규모는 각각 **`$2.81M ~ $5.51M`** 및 **`$6.19M`**(최근 11~12월 주식 거래대금 보정 사후 민감도 `$4.28M ~ $8.40M`)이며, `$10M` 기준 모형별 전체 추가 체결비용 중 `COIN` 단일 종목 비중이 `30.1%~35.1%`를 차지했다. [버퍼·실행비용·운용 규모 검수](docs/executive_summary.md#관측-호가거래량-기반-모형별-손익분기-운용-규모capacity-검수-vs-385bpdollar)
- **기관 규모 확장 2×2 설계 개선 & 대칭 비용 밴드 청산(`Exit_SymBand`, `2026-12-08T10:05Z` 사전 동결 · `2026-12-09~12-31` 순수 전향 OOS)**: 리밸런싱 20% 무거래 구간(`Uniform15_DB20`)과 인과 유동성 상한(`LiqCap15_DB20`, $\theta=15\%$)을 결합하면 표본 1h($Y=0.7$) 고정경로 용량이 `$2.81M → $7.07M`(최근 11~12월 `$9.84M`)으로 개선되나 `$10M`에서는 여전히 `−13.26bp`였다. 같은 10종에 상한을 `25%`로 키우는 탐색 안(단독 `−22.71bp`, `NoTrim` 결합 `−19.35bp`)은 모형상 기각됐고, 대신 추가 파라미터 없이 기존 진입 문턱을 대칭 재사용한 청산 규칙(`Exit_SymBand`: 주식 `<= −3%/yr`, 크립토 `<= −c_in`)을 적용하자 `enter+exit` 합계 회전이 `−81.4%`(`11.70 → 2.17배`), 총 회전이 `9.17배`(−43.2%)로 줄며 탐색 표본(5~11월)에서 **`$10M` `Hist 1h Y=0.7` 순초과수익이 `+37.54bp`**(`Exit_0` 대비 **`+50.80bp`**, 95% CI `[+0.135, +0.951]%p`; 패시브 대비 95% CI `[−0.441, +1.150]%p`; 6개 비용 모형 전부 `$10M` 양수, L2 `+49.15bp`, OES `2.4976%`, 청산 0건, 90분위 1h 참여율 `4.8%`)를 기록했다. [2×2 설계 개선 및 `Exit_SymBand` 검증](docs/executive_summary.md#대칭-비용-밴드-청산-히스테리시스exit_symband를-통한-10m-기관-운용-가능성-검증)

- **최종 단순 주력 — 이론 기반 동적 전환 경계 (`Fixed4 + Uniform15 + DB20 + Theory_CostAmort`)**: 과도한 장치 중첩을 피하기 위해 본문 주력은 `고정 4배 · 균등 15% · 20% 완충` 위에 채권 토큰 기회비용($f^* = r_{\text{BUIDL}}$), 종목별 인과 거래비용($c_{\text{in/out},i,t}(W)$, 원시 Parkinson 변동성 + DTCC 정규 T+1 달력), 5월 16일 개편 이후 비중첩 5세션 평균회귀 속도($\hat{\kappa}_t$)만 결합했다(`Theory_CostAmort` 자체가 저유동 종목 비용을 자동 반영해 `COIN` 주문 0건). 워밍업 이후 111세션(`2026-06-15 20:00Z` 무포지션 출발 ~ `11-20`, 패시브 `1.4702%`) 공정 비교에서 고정 기준(`+3%/0%` `−64.92bp`, `+3%/−3%` 일별 `−13.14bp`·5세션 `−3.15bp`)은 모두 `$10M` 적자인 반면, 주력 `Theory_CostAmort`는 **`+24.75bp`**(`Exit_0` 대비 `+89.67bp` `[+0.351, +1.507]%p`, 고정경로 $W^*$ `$30.03M`, L2 `+33.21bp`, 6/6 모형 흑자, 청산 0건; 부록 `Theory_Bellman_5d` `+18.16bp`)를 기록했다. 동일 전략을 USDT(무이자)로만 돌리면 `$10M` 순수익이 `1.40%`(패시브 대비 `−0.07%p`, 24/7 자유현금 `1.39%`)로 적자이며, 증거금까지 BUIDL(OES) 담보를 결합해야 `1.72%`(OES `1.70%`, 0bp 패시브 대비 `+0.23%p` · 동일 25bp 수탁비 패시브 대비 `+0.33%p`, 마진 이자 비중 `84.8%`)로 흑자가 열린다. `변동성 조절`(장기 크립토 꼬리청산 75% 축소)과 `유동성 상한`(`LiqCap15`, 외부 전략 연동 시 용량 안전장치 · `$38.5M`)은 부록 선택 옵션으로 분리했다. [이론 기반 전환 경계 및 단순화 검증](docs/executive_summary.md#이론-기반-동적-전환-경계theory_costamort--theory_bellman_5d-검증) · [공유용 노트북](notebooks/)

## 학회 본표본의 분리 계좌 대조군

**분리 계좌 비교에서는 크립토와 미국 주식·ETF 모두 종목별 계좌 순자산의 2%를 거래소 현금 목표로 둔다.** 고정 배율·VolOnly·쏠림 조절을 같은 현금 기준에서 비교하기 위한 설정이다. 0%·5%에서 결론이 얼마나 달라지는지 함께 제시한다. VolOnly에서 실제 평균 거래소 현금은 통합 순자산의 1.79%였다. 조달시간·변동성에 연동한 별도 실험의 평균은 1.96%였다. [학회용 비교표와 환매시간 가정](docs/executive_summary.md#두-시장에-적용할-버퍼)

아래 담보·거래 규모 비교표는 자금 이동을 제한한 대조군으로, 크립토 5종과 미국 개별주 7종·비레버리지 ETF 3종에 초기자본을 자산군별 50:50으로 배분했다. [공통 자본의 종가 재배분 결과](docs/executive_summary.md#크립토와-주식-캐리의-공통-기간-동시-운용) SOXL은 반도체 지수 일간 수익률의 3배를 추구하므로 투자 표본에서 제외했다. 기존 16종 결과를 확인한 뒤 적용한 편입 기준이다. 아래는 2026년 5월 18일~10월 30일 미국 종가 간 115개 구간, BUIDL 대기이자·거래소 현금 목표 2%의 모의 성과다.

| 거래 규모 | 기간 순수익률 | 초과 샤프 | 일별 ES95 손실 | 청산 |
|---|---:|---:|---:|---:|
| 고정 4배 | 2.086% | 1.43 | 0.033% | 3건 |
| VolOnly (상한 4배) | 2.080% | 1.41 | 0.033% | 3건 |
| 쏠림 조절 | 1.936% | 0.84 | 0.030% | 3건 |

**버퍼가 필요한 이유**는 현물로 가격위험을 헤지했더라도 숏의 증거금을 정해진 시각에 해당 거래소 계좌에서 채워야 하기 때문이다. VolOnly에서 현금 목표 0%·2%·5%의 기간 순수익은 1.644%·2.080%·1.242%, 최대 목표증거금 부족은 통합 NAV의 3.00%·2.21%·1.93%였다. 동일 기간 전액 BUIDL 대기의 모형 수익은 1.545%였다. 버퍼를 얼마나 보유할지는 감수할 부족 위험과 포기할 이자의 교환관계로 평가한다.

[학회용 수익·버퍼 결과](docs/executive_summary.md) · [담보 회계분해·마진 경계](docs/collateral_accounting_and_margin_bounds.md) · [편입 기준과 연구 설계](docs/research_design.md) · [원장 감사](docs/verification_audit_log.md) · [기존 개별 실험](docs/empirical_results_v1.md)

## 디렉터리 구조

```text
finda-perp-collateral/
├── README.md
├── pyproject.toml
├── requirements.txt
├── .gitignore
├── configs/
│   ├── crypto_arb.toml          # ③ BTC·ETH 현선물 캐리 기준선 및 P0 실행 파라미터
│   ├── equity_factors.toml      # ①②④ 주식 무기한 레짐 경계 및 사전 고정 임계값
│   └── collateral_paths.toml    # 비미국 $10M 기관 담보 경로 (USDT/BFUSD/RWUSD/BUIDL/USYC/OES)
├── docs/
│   ├── executive_summary.md       # 팀원·독자용 핵심 결론 쉬운 요약 및 3-구간 타임라인
│   ├── research_design.md         # 통합 연구 설계안 · 모듈 명세 · 후속 검증 계획
│   ├── empirical_results_v1.md    # 실증 결과 요약 (Carry 2×2 · Fedwire · 실측 RWA · VolCap4 · 주식 무기한)
│   ├── verification_audit_log.md  # 코드·회계·통계 P0/P1 감사 및 수정·주장 제한 기록
│   ├── data_contracts.md          # Zero Look-Ahead 계약 · Binance 공개 수집 경로 · 레짐 경계
│   ├── collateral_accounting_and_margin_bounds.md  # 담보수익 회계분해 · OES 손익분기 · 격리마진 생존 경계
│   └── collateral.md              # 국채토큰 담보 경로 · 온체인 풀 감사 · 정확 마진 상한식
├── src/finda_perp/
│   ├── collateral/              # calendar.py (공식 Fedwire), ledger.py, buffer.py
│   ├── data_sources/            # binance_crypto.py, binance_tradfi.py
│   ├── strategies/              # arb_replication.py, carry_sim.py, equity_carry_sim.py, common_capital.py, crowding.py
│   ├── evaluation.py            # Newey-West HAC, Excess Sharpe, Block Bootstrap, McNemar/Fisher
│   └── experiments/
│       ├── common_capital_carry.py              # 15종 공통 자본 캐리 & 온레저 OES 민감도
│       ├── common_capital_buffer_audit.py       # 공통 원장 0/2/5% 버퍼 검수
│       ├── common_capital_execution_audit.py    # 회전율 · 3.85bp 손익분기 · 두 잔고 대응 부트스트랩
│       ├── common_capital_capacity_audit.py     # 실측 1h 거래대금·L2 오더북 기반 AUM 운용 용량(Capacity) 검수
│       ├── common_capital_liquidity_cap.py      # 인과 유동성 비례 상한 · 20% 무거래 구간 2×2 용량 확장 분해
│       ├── common_capital_exit_hysteresis.py    # 대칭 비용 밴드 청산(`Exit_SymBand`) $10M 용량·위험 검증
│       ├── common_capital_theory_switching.py   # 채권금리·거래비용·평균회귀 기반 동적 전환 경계(`Theory_CostAmort`)
│       ├── crypto_dynamic_collateral.py         # 크립토 5종 동적 담보 제어(Krestenko et al. 2026) · 5% 버퍼 · 비상감액
│       ├── crypto_conference_validation.py      # 크립토 5종 온레저 $10M · 바이낸스 공식 계층 MMR · 실측 BUIDL · LOO 검증
│       ├── collateral_v5.py                     # Fedwire · USYC 면제 · 풀 우선 체결 · SGOV 기준선
│       ├── carry_p0_2x2.py                      # P0 수정 캐리 레버리지 곡선 & 고정경로 2×2 분해
│       ├── carry_robustness_and_empirical.py    # Fedwire 청산 검정 · 2026 실측 RWA APY · 5종목 강건성
│       ├── carry_vol_only.py                    # 5종목 VolOnly/VolCap4 동적 레버리지 & 외표본 대조군 검정
│       ├── carry_dynamic_buffer_and_unwind.py   # 두-계정 거래소 현금 버퍼 프론티어 & 현물 매각 민감도
│       ├── joint_carry_overlay.py              # 두 시장의 캐리 규모·담보·버퍼 결합 검정
│       ├── equity_carry_and_shared_pool.py      # Window 3 미국주식·ETF 캐리(T+1) & 크립토·주식 동적 공유 풀
│       ├── equity_crowding_backtest.py          # 2026 바이낸스 주식 무기한 ①②④ 백테스트 및 부트스트랩
│       └── audit_binance_coverage.py            # Binance TradFi 활성 종목 및 Vision 5분 OI 커버리지 감사
├── notebooks/
│   ├── 01_collateral_and_ledger_overview.ipynb          # 15종 통합 원장 · 이자 원천 · 버퍼 · OES 재현
│   ├── 02_10m_capacity_and_theory_switching.ipynb       # $10M 비용 · 1차 개선 · 이론 기반 기준 · 최종 최신화
│   ├── 03_team_strategy_sandbox.ipynb                   # 팀원용 차익거래 시그널 교체 및 자동 검증 샌드박스
│   └── 04_crypto_dynamic_collateral_krestenko.ipynb     # 크립토 5종 동적 담보 제어 · 5% 버퍼 · 비상감액 재현
├── data/
│   ├── manifests/               # 원자료 SHA-256 해시 · Binance 커버리지 · 공식 계층 MMR 스냅샷 (Git 추적)
│   └── raw/                     # 로컬 원자료 캐시 (.gitignore 제외)
├── results/
│   ├── benchmarks/              # 기준선 산출물 SHA-256 manifest
│   └── runs/                    # 실행 결과 출력 (.gitignore 제외)
└── tests/
    ├── fixtures/sample_event_driven.csv
    ├── test_capacity_audit.py
    ├── test_carry_sim.py
    ├── test_collateral_and_calendar.py
    ├── test_common_capital.py
    ├── test_crypto_dynamic_collateral.py
    ├── test_equity_carry.py
    └── test_evaluation_and_crowding.py
```

---

## 빠른 시작

통합 실험에는 크립토 5종의 시간봉·금리, 투자 대상 주식·ETF의 현물·마크·펀딩, 주식 쏠림 횡단면, BUIDL·USYC·Aave 금리의 로컬 원자료가 필요하다. 크립토 쏠림용 Binance Vision 자료와 11월 크립토 연장분은 누락 시 내려받는다. 기본 실행은 15종 결과를 `results/runs/joint_carry_overlay_ex_soxl/`에 쓴다. `--include-soxl`을 주면 이전 16종을 별도 경로에 재현한다. [결과 파일 검증 해시](results/benchmarks/manifest.json)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# 1. 단위 테스트 (원장 불변조건 · Fedwire 달력 · 격리마진 공식 · 캐리 시뮬레이터 · 평가 지표)
pytest -v

# 크립토 5종 동적 담보 제어 (2024-04~2026-10 본표본 · 2021-04~2024-03 사전 설계/스트레스 · 5% 버퍼)
python -m finda_perp.experiments.crypto_dynamic_collateral
python -m finda_perp.experiments.crypto_conference_validation

# 주문 시점의 공통 자본, 고정 2% 버퍼 (2026년 15종 주식+크립토)
python -m finda_perp.experiments.common_capital_carry
python -m finda_perp.experiments.common_capital_buffer_audit
python -m finda_perp.experiments.common_capital_execution_audit
python -m finda_perp.experiments.common_capital_capacity_audit
python -m finda_perp.experiments.common_capital_liquidity_cap
python -m finda_perp.experiments.common_capital_exit_hysteresis
python -m finda_perp.experiments.common_capital_theory_switching

# 팀원 공유용 노트북 실행 (선행 CSV 생성: 위 common_capital_carry / capacity_audit / liquidity_cap 먼저 실행 필요)
jupyter lab notebooks/03_team_strategy_sandbox.ipynb

# 분리 계좌·종가 재배분 및 11월 연장 검증
python -m finda_perp.experiments.joint_carry_overlay
python -m finda_perp.experiments.carry_buffer_attribution
python -m finda_perp.experiments.carry_cash_horizon
python -m finda_perp.experiments.carry_buffer_attribution --liquidity-rules
python -m finda_perp.experiments.carry_liquidity_coverage

# 2. 크립토 캐리 P0 레버리지 곡선 및 고정경로 2×2 분해 (로컬 패널 필요)
python -m finda_perp.experiments.carry_p0_2x2

# 3. Fedwire 청산 유의성 검정 · 2026 실측 RWA APY · 5종목 강건성
python -m finda_perp.experiments.carry_robustness_and_empirical

# 4. 5종목 VolOnly/VolCap4 동적 레버리지 및 거래소 현금 버퍼 프론티어 · 매각 민감도
python -m finda_perp.experiments.carry_vol_only
python -m finda_perp.experiments.carry_dynamic_buffer_and_unwind

# 5. Window 3 (2026) 미국주식·ETF 현선물 캐리(T+1) 및 크립토·주식 동적 공유 풀 통제 비교
python -m finda_perp.experiments.equity_carry_and_shared_pool

# 6. 2026 바이낸스 주식 무기한 ①②④ 백테스트 및 VolOnly 대조 검정
python -m finda_perp.experiments.equity_crowding_backtest

# 7. 유동성 버퍼 · 공식 Fedwire · 풀 우선 체결 기준선 (로컬 data/raw/rwa 및 legacy_ps 캐시 필요)
python -m finda_perp.experiments.collateral_v5
```

---

## 재현성 및 시각 규칙

- 신호는 `available_at <= decision_ts < fill_ts`를 기준으로 구성한다. 주식은 뉴욕 15시 수량 결정·16시 모의 체결, 토큰 금리는 전일 자료를 사용한다. DTB3에는 역방향 보간을 적용하지 않는다.
- `data/raw/` 및 `results/runs/`는 Git에서 제외하고, [data/manifests/data_manifest.json](data/manifests/data_manifest.json)과 [data/manifests/binance_coverage.json](data/manifests/binance_coverage.json)으로 출처와 무결성 해시를 관리합니다.
