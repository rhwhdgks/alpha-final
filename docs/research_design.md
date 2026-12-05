# 통합 연구 설계안 (`finda-perp-collateral`)

> 기준일: `2026-12-05` · 기준 기관: 비미국 `$10M` 기관(`Reg S`) · 주력 토큰: `BUIDL · USYC`

---

## 1. 핵심 연구 질문 및 모듈 정의

**핵심 질문**
> *24/7 무기한선물(크립토·미국주식)에서 동일한 포지션 신호와 초기자본을 운용할 때, **국채토큰 담보·유동성 버퍼·동적 레버리지**는 (a) 자본의 기회비용(대기자금 vs 증거금 이자), (b) 결제·환매 지연 마찰(Fedwire·온체인 풀), (c) 강제청산 꼬리위험을 어떻게 바꾸는가?*

**공식 모듈 명칭**
| 모듈 | 코드 위치 | 역할 |
|---|---|---|
| **`carry`** (③) | `strategies/arb_replication.py`, `strategies/carry_sim.py`, `strategies/equity_carry_sim.py` | 시장중립 현물 롱 + 무기한 숏 차익거래 (`BTC·ETH` 및 5대 코인 기준선 + `2026` 미국주식·ETF `T+1` 확장) |
| **`crowding_ls`** (①) | `strategies/crowding.py`, `experiments/equity_crowding_backtest.py` | 횡단면 레버리지 쏠림 롱숏 (`0.5 * (z_cs(premium) + z_cs(dlog_oi_qty))`, 달러·베타 중립) |
| **`orderflow`** (②) | `strategies/crowding.py`, `experiments/equity_crowding_backtest.py` | 정규장 테이커 매수−매도 불균형 (`①` 조건부 한계 증분 검정) |
| **`crowding_overlay`** (④) | `strategies/crowding.py`, `experiments/equity_crowding_backtest.py` | 쏠림 기반 동적 레버리지 오버레이 (`\|C_i\| > trailing P90` 시 목표 노출 50% 축소) |
| **`collateral`** | `collateral/calendar.py`, `collateral/ledger.py`, `collateral/buffer.py` | 공식 Fedwire 달력, 단일 현금·담보 원장, `Pool-First Fill`, `USYC` 일 `$1M` 면제, 정확 격리마진 상한 |

---

## 2. 엔진 간 수학적·경제적 연결 규격

1. **책임 분리 (Single Unified Ledger)**:
   - 알파 엔진(`carry`, `crowding_ls`)은 `(decision_ts, symbol, target_qty)`만 산출한다.
   - 리스크 오버레이(`crowding_overlay` 또는 `VolOnly`)는 허용 노출 배수(`scale ∈ (0, 1]`)만 산출한다.
   - 현물·선물·담보·송금 중 자금·환매 대기·청산 판정은 단일 원장(`collateral/ledger.py`)과 시뮬레이터(`strategies/carry_sim.py`)가 시각순(`available_at <= decision_ts < fill_ts`)으로 일괄 집행한다.
2. **채널 식별 (`2×2` 고정 주문경로 분해)**:
   - 재투자 피드백을 제거한 고정 주문경로에서 **대기자금 이자(Idle) × 증거금 이자(Margin)** 4개 셀과 **수익형 대조군(`BFUSD` · `RWUSD` · `Aave V3 USDC` · `OES`)**을 함께 비교한다.
   - 핵심 가설: 국채토큰은 강제청산 횟수를 직접 낮추지 않으며, 유휴·저배율 구간의 기회비용(`cash drag`)을 제거해 **보수적 레버리지 구간의 샤프 곡선을 평탄화**한다.
3. **④ 동적 레버리지 식별 검정 (과적합 방지)**:
   - ④는 반드시 **(a) 인과적 동일 평균 총노출 고정 축소(`Fixed CausalExp`)**와 **(b) 단순 과거 변동성 스케일링(`VolOnly CausalExp`)** 두 대조군을 상대로 짝지은 블록 부트스트랩(paired block bootstrap)에서 순초과수익·동시 마크낙폭(`SyncMarkDD`)·기대손실(`ES95`)을 검정한다.
   - 두 대조군을 이기지 못하면 기각하고 더 단순한 대조군(`VolOnly`)을 채택한다.

---

## 3. 실증 진행 현황 및 후속 검증 범위

| 단계 | 범위 | 현재 상태 | 주요 결과 요약 |
|---|---|---|---|
| **1단계** | 유동성 버퍼 · 공식 Fedwire 달력 · `Pool-First Fill` · 온체인 풀 감사 (`collateral_v5.py`) | **완료** | `BTC 추세` 10% 버퍼 부족률 `46.7% → 13.3%`, `FOMC` `T-2` 예약 `16.3% → 0.0%` |
| **2단계** | `carry` P0 수정(`carry_sim.py`) · `2×2` 분해 · Fedwire 청산 검정 · 2026 실측 RWA APY · 5종목 강건성 | **완료** | `BTC 4x` 연 `10.85%` (`SR 3.78`), 대기자금 이자 비중 `94.9%`, Fedwire 지연 시 `BTC 10x`·`ETH 5~10x` 청산 유의 급증 |
| **3단계** | 2026 바이낸스 주식 무기한 50종 ①·②·④ 1회 검정 (`equity_crowding_backtest.py`) | **완료** | ①·②·④ 모두 채택 근거 부족 판정; 꼬리위험 제어는 **`VolOnly` 변동성 스케일링**이 압도적 우위 |
| **4단계** | Window 3 미국주식·ETF 현선물 캐리(`T+1`) + 크립토·주식 동적 공유 풀 통제 비교 (`equity_carry_and_shared_pool.py`) | **완료** | SEC `T+1`·마감 봉 선행 `M_high` 반영 시 `VolCap4+Buf2` 단독 무청산(`5.23%`, `SR 1.72`), `BUIDL` 유휴이자와 교차 풀링의 경제적 대체성 확인 |
