# `finda-perp-collateral`

**Tokenized Treasury Collateral, Liquidity Buffers, and Dynamic Leverage for 24/7 Perpetual Futures**

24/7 무기한선물(크립토 · 미국주식)에서 동일한 전략·초기자본·청산위험 예산 하에 **국채토큰 담보(`BUIDL · USYC`)**, **유동성 버퍼(공식 Fedwire · `Pool-First Fill`)**, **동적 레버리지**가 자본 기회비용(`대기자금 vs 증거금`), 결제·환매 지연 마찰, 강제청산 꼬리위험을 어떻게 바꾸는지 검증하는 정량 연구 저장소입니다.

---

## 한눈에 보는 핵심 결론

전체 내용을 쉽게 정리한 요약본은 [docs/executive_summary.md](docs/executive_summary.md)에서 확인할 수 있습니다.

1. **안 터지고 버는 레버리지 규칙 (`VolCap4 + 거래소 현금 버퍼 2%`)**: 고정 배율(`3x~5x`)은 급등락 종목(`XRP · SOXL · MU`)에서 청산되고, 상한 없는 변동성 배율(`VolOnly 10x`)은 저변동성 구간에서 과잉 레버리지를 유발합니다. 변동성에 따라 배율을 낮추되 **`4배` 상한(`VolCap4`) + 거래소 상시 현금 버퍼 `2%`(`Buf2`)** 조합이 크립토(5종, `SR 3.49→4.75`)와 2026 미국주식·ETF(11종 SEC `T+1` 원장, **유일한 청산 `0건` · 연 `5.23%` · `SR 1.72`**) 모두에서 가장 일관되게 작동했습니다.
2. **국채토큰(`BUIDL · USYC`)의 진짜 역할**: 국채토큰 자체가 청산을 줄여주는 것이 아니라, **거래 없이 쉬는 대기자금에 연 `3.5~4%` 이자**를 붙여줍니다(크립토 이자 효과의 **88~98%**). 덕분에 무리한 고배율 없이 보수적 저배율(`2~4배`)로 안전하게 운용해도 샤프가 유지됩니다. 단, 주말 Fedwire 휴장 시 외부 토큰을 즉시 못 옮기므로 거래소 `2%` 현금 버퍼가 필수입니다.
3. **크립토·주식 공유 풀과 국채토큰은 대체 관계**: 무이자 `USDT`에서는 크립토 휴면기(`1.7%` 활성) 자금을 미국주식으로 옮기는 동적 공유 풀이 50:50 분리 대비 **`+2.21%p` (`p=0.000`)** 압도적입니다. 반면 실측 `BUIDL`(`3.45%`) 환경에서는 매일 자금을 옮길 때 생기는 **`T+1` 결제 대기(`5.77%`)와 회전율 수수료(`57bp`)** 때문에, 단순 50:50 분리(`SR 1.26`)나 주간 재배분(`4.72%`, `SR 1.13`)이 일별 공유 풀(`4.68%`, `SR 0.88`)보다 효율적이었습니다.
4. **복잡한 알파보다 단순 변동성 관리**: 2026 바이낸스 주식 무기한 50종 전수(`166`거래일) 검증에서 쏠림 역추세(`①`)·주문흐름(`②`)·쏠림 오버레이(`④`)는 모두 비용 차감 후 채택 근거가 부족했으며, 꼬리위험 제어는 **단순 과거 변동성 스케일링(`VolOnly`)**이 압도적으로 우월했습니다.
5. **소급·과적합 배제(3-구간 분리)**: `Window 1` (`2020~2024.03`, 출시 전 반사실 `DTB3-보수`) · `Window 2` (`2024.03~2026.03`, 크립토+실측 Aave) · `Window 3` (`2026.04~10`, 100% 실측 RWA + 2026 주식 무기한 `3A/3B/3C`)로 엄격히 분리해 검증했습니다.

---

## 1. 연구 아키텍처

```text
[전략 · 포지션 엔진]                                [공통 자본 · 리스크 레이어]
  ├── carry (③ 시장중립 현선물 차익거래)       ┐
  │     · 기준 실증: BTC·ETH + 5대 코인        │   ┌─ 국채토큰 대기자금·증거금 (BUIDL · USYC / BFUSD · RWUSD · OES)
  │     · 확장 대상: 미국주식·ETF 무기한       ├──▶├─ 유동성·청산 버퍼 (공식 Fedwire · Pool-First Fill · USYC 면제)
  └── 2026 바이낸스 주식 무기한 (①②④ 검정)    ┘   └─ 동적 레버리지 제어 ◀── VolOnly 변동성 스케일링 (④ 대비 우위 채택)
        · 50종 전수 커버리지 (생존편향 제거)
```

### 핵심 연구 질문
1. **자본 기회비용 분해**: 국채토큰의 수익·샤프 개선은 **대기자금(유휴현금) 이자**와 **증거금 이자**로 어떻게 분해되며, 저배율 구간의 샤프 곡선을 어떻게 바꾸는가?
2. **24/7 거래 vs 평일 은행 결제 마찰**: 온체인 즉시 환매 풀 고갈 시 공식 Fedwire 휴장(주말·공휴일)이 자금 투입 부족률과 고배율 강제청산에 어떤 비대칭 타격을 주는가?
3. **2026 주식 무기한 확장 및 꼬리위험 제어**: 횡단면 쏠림(`①`)·테이커 주문흐름(`②`)·쏠림 오버레이(`④`)가 엄격한 인과성·비용·대조군 조건을 통과하는가, 아니면 단순 변동성 스케일링(`VolOnly`)이 우월한가?

---

## 2. 주요 실증 결과 요약

세부 표와 통계 검정 결과는 [docs/empirical_results_v1.md](docs/empirical_results_v1.md)에 정리되어 있습니다.

| 검증 영역 | 핵심 결과 |
|---|---|
| **유동성 버퍼 & 결제 마찰** (`collateral_v5.py`) | 전 풀 고갈 스트레스 모형에서 `BTC 추세` 10% 현금 버퍼 적용 시 자금 부족률 **`46.7% → 13.3%`** (`21/45 → 6/45`, McNemar `p = 6.1e-5`), `FOMC` `T-2` 예약 환매 적용 시 **`16.3% → 0.0%`** (`14/86 → 0/86`, `p = 1.2e-4`). |
| **크립토 캐리 레버리지 평탄화** (`carry_p0_2x2.py`) | `BTC` (`2020.01~2026.10`, `low` 수수료, 24h 리밸런싱): `4x→2x` 배율 축소 시 `USDT` 초과 샤프는 **`2.63 → 2.34` (`-0.29`)** 하락하나, 국채토큰(`TT Full`)은 **`3.78 → 3.77` (`-0.01`)**으로 무청산 구간(`1~4x`) 샤프 평탄화. |
| **고정 주문경로 `2×2` 분해** (`carry_p0_2x2.py`, 5대 코인) | 추가 국채 이자의 **88~98%가 대기자금(Idle)**에서 발생(`BTC 4x`: 대기자금 **`94.9%`** vs 증거금 `5.1%`, 5대 코인 `BTC·ETH·XRP·DOGE·SOL` 전 종목 `94.4~94.9%` 수렴). 단, 보유비중 `50%+` 고가동 구간에서는 `OES BUIDL`이 `Idle-Only`(`+20.7bp/yr`, `p < 0.001`) 및 `Aave`(`+24.1bp/yr`)를 역전. |
| **Fedwire 주말 보충 지연 청산** (`carry_robustness_and_empirical.py`) | 주말 보충 차단 시 `BTC ≤ 4x`는 7년간 청산 **`0건`** 유지(`ETH`는 `3x`에서 `1건`, `≤ 2x`에서 `0건`). 반면 고배율은 청산 유의 급증(`BTC 10x: 13→21건`, 부트스트랩 `p = 0.003`; `ETH 5·7·10x` 전부 `p < 0.05`). |
| **동적 레버리지 · 거래소 버퍼 · 매각 민감도** (`carry_vol_only.py`, `carry_dynamic_buffer_and_unwind.py`) | 5종목 공통 `2,222`일(`h=0%`): `VolCap4_k6_LongPre`는 `Fixed_4x` 대비 청산을 `Ideal 42→10건`, `Fedwire RebalOnly 55→12건`, `Both 49→12건`으로 감축. 동일 두-계정 대조(`Fedwire_Both · VolCap4_k5`)에서 `Static_2pct` 버퍼가 `0%` 대비 `SR 3.49 → 4.75`(`p = 0.003`), `ES95 0.097% → 0.046%`(`p = 0.001`) 개선. 현물 동시 매각 민감도(`barrier_synced`)에서 1시간 지연 매각이 `XRP` MDD(`-28.45% → -1.48%`)의 주원인임을 확인. |
| **2026 주식 무기한 ①②④ 검정** (`equity_crowding_backtest.py`) | `2026-05-31` 이전 상장 50종 전수(`166`거래일, `+1h` 엄격 체결): ① 쏠림 L/S(5bp 연 `-24.01%`), ② 주문흐름 증분(`p = 0.627`), ④ 쏠림 오버레이 모두 채택 근거 부족. 꼬리위험 제어는 **`VolOnly` 변동성 스케일링**이 동시 마크낙폭 `-0.33%p`, `ES95 -1.54%p`(`p = 1.00`)로 압도적 우위. |
| **Window 3 미국주식·ETF 캐리 & 동적 공유 풀** (`equity_carry_sim.py`, `equity_carry_and_shared_pool.py`) | 11종 미국주식·ETF(`2026-05-18~10-30`, SEC `T+1` 정산·마감 봉 선행 `M_high` 청산 검사): 고정배율(`3x/4x/5x`: `1/5/14건` 청산)과 무버퍼 `VolCap4+Buf0`(`3건` 청산)은 모두 청산이 발생한 반면 **`BUIDL_VolCap4_k5_Buf2`만 `0건` 청산(`5.23%`, `SR 1.72`, `3B 8.32% → 3C 3.16%`)**으로 생존. 16종 동일 활성경로 대조에서 `BUIDL` 순수 이자 격차는 `Crypto_Only +3.30%p → Separate +1.95%p → Equity_Only +0.58%p → Dynamic_Shared_Pool +0.05%p`로 단조 감소해 유휴이자와 교차 풀링의 **경제적 대체성**을 확인. |

---

## 3. 디렉터리 구조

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

## 4. 빠른 시작

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# 1. 단위 테스트 (원장 불변조건 · Fedwire 달력 · 격리마진 공식 · 캐리 시뮬레이터 · 평가 지표)
pytest -v

# 2. 크립토 캐리 P0 레버리지 곡선 및 고정경로 2×2 분해 (공개 Binance API/Vision + FRED 자동 캐시)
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

## 5. 재현성 및 인과성 원칙

- 모든 피처·신호·금리는 `available_at <= decision_ts < fill_ts`를 엄격히 준수하며, 거시 금리(`DTB3`)에 역방향 보간(`bfill`)을 금지합니다.
- `data/raw/` 및 `results/runs/`는 Git에서 제외하고, [data/manifests/data_manifest.json](data/manifests/data_manifest.json)과 [data/manifests/binance_coverage.json](data/manifests/binance_coverage.json)으로 출처와 무결성 해시를 관리합니다.
