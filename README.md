# 크립토·미국주식 무기한선물 캐리와 국채토큰 담보

크립토와 미국주식·ETF에서 현물 롱·무기한선물 숏 캐리를 운용한다. **고정 배율·VolOnly·쏠림 조절을 적용했을 때, 국채토큰 담보와 현금 버퍼가 비용 후 수익, 자금 부족, 청산 위험을 어떻게 바꾸는가?** 같은 주문에서 발생하는 담보 이자와, 현금 가용성이 체결을 바꾸면서 생기는 손익을 각각 측정한다.

## 공통 자본으로 동시에 운용한 결과

크립토와 미국주식의 현선물 캐리가 공통 자본에서 주문을 내도록 구현했다. 거래소 현금 목표는 전체 NAV의 2%다. 2026년 5월 18일~11월 20일 미국 종가 기준 비용 후 수익률은 BUIDL 대기자금을 쓴 VolOnly +2.483%, 고정 4배 +2.500%, 쏠림 조절 +2.089%였다. VolOnly의 평균 자본 투입 비중은 주식·ETF 90.74%, 크립토 0.49%였다. [통합 원장 결과와 위험 지표](docs/executive_summary.md#주문-시점의-공통-자본-원장)

연구자가 확인해 전달한 담보 적용 범위에 따라 미국주식·ETF 10종을 포함한 15종 모두를 BUIDL 담보 분석에 포함했다. 같은 VolOnly 주문에서 대기자금과 납입 증거금 원금 전액에 BUIDL 금리를 적용하면 이자는 각각 5.64bp와 32.33bp다. 합계는 시작 자본 대비 37.97bp이며, 추가 수탁비와 헤어컷 효과를 반영하기 전 모의 기간수익률은 2.8062%다. [같은 주문에서 이자를 분해한 결과](docs/executive_summary.md#같은-주문에서-대기자금과-선물-증거금이-벌어들인-이자)

동일 기간 전액 BUIDL 보유 수익은 **1.7408%**였다. 캐리의 추가수익 1.0654%p는 기존 수수료 외에 양쪽 체결 명목당 평균 4.17bp의 추가 비용이 들면 소진된다. [2% 버퍼와 실행비용 검수](docs/executive_summary.md#공통-원장의-버퍼와-실행비용-검수)

## 학회 본표본의 분리 계좌 대조군

**분리 계좌 비교에서는 크립토와 미국 주식·ETF 모두 종목별 계좌 순자산의 2%를 거래소 현금 목표로 둔다.** 고정 배율·VolOnly·쏠림 조절을 같은 현금 기준에서 비교하기 위한 설정이다. 0%·5%에서 결론이 얼마나 달라지는지 함께 제시한다. VolOnly에서 실제 평균 거래소 현금은 통합 순자산의 1.79%였다. 조달시간·변동성에 연동한 별도 실험의 평균은 1.96%였다. [학회용 비교표와 환매시간 가정](docs/executive_summary.md#두-시장에-적용할-버퍼)

아래 담보·거래 규모 비교표는 자금 이동을 제한한 대조군으로, 크립토 5종과 미국 개별주 7종·비레버리지 ETF 3종에 초기자본을 자산군별 50:50으로 배분했다. [공통 자본의 종가 재배분 결과](docs/executive_summary.md#크립토와-주식-캐리의-공통-기간-동시-운용) SOXL은 반도체 지수 일간 수익률의 3배를 추구하므로 투자 표본에서 제외했다. 기존 16종 결과를 확인한 뒤 적용한 편입 기준이다. 아래는 2026년 5월 18일~10월 30일 미국 종가 간 115개 구간, BUIDL 대기이자·거래소 현금 목표 2%의 모의 성과다.

| 거래 규모 | 기간 순수익률 | 초과 샤프 | 일별 ES95 손실 | 청산 |
|---|---:|---:|---:|---:|
| 고정 4배 | 2.086% | 1.43 | 0.033% | 3건 |
| VolOnly (상한 4배) | 2.080% | 1.41 | 0.033% | 3건 |
| 쏠림 조절 | 1.936% | 0.84 | 0.030% | 3건 |

**버퍼가 필요한 이유**는 현물로 가격위험을 헤지했더라도 숏의 증거금을 정해진 시각에 해당 거래소 계좌에서 채워야 하기 때문이다. VolOnly에서 현금 목표 0%·2%·5%의 기간 순수익은 1.644%·2.080%·1.242%, 최대 목표증거금 부족은 통합 NAV의 3.00%·2.21%·1.93%였다. 동일 기간 전액 BUIDL 대기의 모형 수익은 1.545%였다. 버퍼를 얼마나 보유할지는 감수할 부족 위험과 포기할 이자의 교환관계로 평가한다.

[학회용 수익·버퍼 결과](docs/executive_summary.md) · [편입 기준과 연구 설계](docs/research_design.md) · [원장 감사](docs/verification_audit_log.md) · [기존 개별 실험](docs/empirical_results_v1.md)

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
│   └── collateral.md              # 국채토큰 담보 경로 · 온체인 풀 감사 · 정확 마진 상한식
├── src/finda_perp/
│   ├── collateral/              # calendar.py (공식 Fedwire), ledger.py, buffer.py
│   ├── data_sources/            # binance_crypto.py, binance_tradfi.py
│   ├── strategies/              # arb_replication.py, carry_sim.py, equity_carry_sim.py, crowding.py
│   ├── evaluation.py            # Newey-West HAC, Excess Sharpe, Block Bootstrap, McNemar/Fisher
│   └── experiments/
│       ├── collateral_v5.py                     # Fedwire · USYC 면제 · 풀 우선 체결 · SGOV 기준선
│       ├── carry_p0_2x2.py                      # P0 수정 캐리 레버리지 곡선 & 고정경로 2×2 분해
│       ├── carry_robustness_and_empirical.py    # Fedwire 청산 검정 · 2026 실측 RWA APY · 5종목 강건성
│       ├── carry_vol_only.py                    # 5종목 VolOnly/VolCap4 동적 레버리지 & 외표본 대조군 검정
│       ├── carry_dynamic_buffer_and_unwind.py   # 두-계정 거래소 현금 버퍼 프론티어 & 현물 매각 민감도
│       ├── joint_carry_overlay.py              # 두 시장의 캐리 규모·담보·버퍼 결합 검정
│       ├── equity_carry_and_shared_pool.py      # Window 3 미국주식·ETF 캐리(T+1) & 크립토·주식 동적 공유 풀
│       ├── equity_crowding_backtest.py          # 2026 바이낸스 주식 무기한 ①②④ 백테스트 및 부트스트랩
│       └── audit_binance_coverage.py            # Binance TradFi 활성 종목 및 Vision 5분 OI 커버리지 감사
├── data/
│   ├── manifests/               # 원자료 SHA-256 해시 및 Binance 커버리지 감사 manifest (Git 추적)
│   └── raw/                     # 로컬 원자료 캐시 (.gitignore 제외)
├── results/
│   ├── benchmarks/              # 기준선 산출물 SHA-256 manifest
│   └── runs/                    # 실행 결과 출력 (.gitignore 제외)
└── tests/
    ├── fixtures/sample_event_driven.csv
    ├── test_carry_sim.py
    ├── test_collateral_and_calendar.py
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

# 주문 시점의 공통 자본, 고정 2% 버퍼
python -m finda_perp.experiments.common_capital_carry
python -m finda_perp.experiments.common_capital_buffer_audit
python -m finda_perp.experiments.common_capital_execution_audit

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
