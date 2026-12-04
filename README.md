# `finda-perp-collateral`

**Tokenized Treasury Collateral, Liquidity Buffers, and Crowding-Aware Dynamic Leverage for 24/7 Perpetual Futures**

> 통합 연구 방향 (`2026-12-04` 확정): **시장중립 현선물 차익거래(`carry`, ③)** + **횡단면 레버리지 쏠림·주문흐름(`crowding_ls` ① · `orderflow` ②)** → **공통 국채토큰 증거금 · 청산 버퍼 · 동적 레버리지(`collateral/` · `crowding_overlay` ④)**

---

## 1. 연구 아키텍처

```text
[알파 · 포지션 엔진]                              [공통 자본 · 리스크 레이어]
  ├── carry (③ 시장중립 현선물 차익거래)       ┐
  │     · 기준 실험: BTC·ETH (He et al. 2026)  │   ┌─ 국채토큰 증거금·대기자금 (BUIDL · USYC · USTB / BFUSD · RWUSD)
  │     · 2026 확장: 바이낸스 주식 무기한       ├──▶├─ 청산 버퍼 (공식 Fedwire · 풀 우선 체결 · T-2 · MAE/kσ)
  └── crowding_ls (①) + orderflow (②)         ┘   └─ 동적 레버리지 ◀── crowding_overlay (④ 쏠림 리스크 조절)
        · 횡단면 프리미엄/OI 쏠림 롱숏 (베타중립)
```

### 핵심 연구 질문
1. **동일한 거래·초기자본·청산위험 예산** 하에서, 국채토큰의 기여는 **증거금 이자**와 **대기자금(유휴현금) 이자**로 어떻게 분해되는가?
2. **결제·환매 마찰**(공식 Fedwire 운영시간, 온체인 즉시환매 풀 한도, `BUIDL 13e0` 풀 종료, `USYC` 일 `$1M` 면제)이 실제 현금 부족과 강제청산에 어떤 영향을 주는가?
3. **횡단면 쏠림 신호(`①`)**는 주식·크립토 무기한에서 (a) 독립적인 베타중립 알파를 만드는가, 그리고 (b) **`④` 리스크 오버레이**로서 동일 평균 노출 축소·단순 변동성 스케일링 대비 꼬리위험(`MAE`·담보부족·청산)을 유의하게 줄이는가?

---

## 2. 팀 역할 및 소유 경계

| 담당 | 소유 모듈 | 핵심 산출물 |
|---|---|---|
| **공통 자본 · 리스크 · ④** | `src/finda_perp/collateral/`, `evaluation.py`, `strategies/crowding.py` (④), `experiments/collateral_v5.py` | 단일 현금·담보 원장, 공식 Fedwire 달력, `Pool-First Fill`, `2×2` (대기이자×증거금이자) 분해, ④ 오버레이 짝지은 검정 |
| **③ 시장중립 차익거래 (곽수진)** | `src/finda_perp/strategies/arb_replication.py`, `configs/crypto_arb.toml` | `He et al. (2026)` BTC·ETH 재현 기준선 + `backtest.py` P0 수정(체결 시차·마크 OHLC·펀딩 순서·초과샤프) 후 공통 원장 연결 |
| **①② 횡단면 쏠림 · 주문흐름** | `src/finda_perp/strategies/crowding.py`, `configs/equity_factors.toml` | Binance Vision `metrics` OI 커버리지 감사, 정규장 프리미엄/OI 횡단면 `IC`·순손익, ② 테이커 흐름 증분 검정 |

---

## 3. 디렉터리 구조

```text
finda-perp-collateral/
├── README.md
├── pyproject.toml
├── requirements.txt
├── .gitignore
├── configs/
│   ├── crypto_arb.toml          # ③ BTC/ETH 재현·레버리지·리밸런싱 공통 파라미터
│   ├── equity_factors.toml      # ①②④ 주식 무기한 유니버스·레짐 경계·사전 고정 임계값
│   └── collateral_paths.toml    # 비미국 $10M 기관 담보 경로 (USDT/BFUSD/RWUSD/BUIDL/USYC/OES)
├── docs/
│   ├── research_design.md       # 통합 연구 설계안 · KEEP/DROP 판정 · 1개월 실행 계획
│   ├── evaluation_audit.md      # Astra·Sol 교차 감사 보고서 (코드 P0 결함·사실 정정 포함)
│   ├── data_contracts.md        # Binance 무료 수집 경로 · available_at <= decision_ts 계약
│   ├── collateral.md            # 국채토큰 담보·버퍼·Fedwire·풀 우선 체결 명세
│   └── references/              # 팀원 원본 설계·보고서 마크다운 스냅샷
├── src/finda_perp/
│   ├── collateral/              # calendar.py, ledger.py, buffer.py
│   ├── strategies/              # arb_replication.py, crowding.py
│   ├── evaluation.py            # Newey-West HAC, Excess Sharpe, Block Bootstrap, McNemar/Fisher
│   └── experiments/             # collateral_v5.py, rail_comparison.py, sgov_breakeven.py
├── data/
│   ├── manifests/               # 원자료 해시·관측창·출처 manifest (Git 추적)
│   └── raw/                     # 로컬 원자료 캐시 (.gitignore 제외)
├── results/
│   ├── benchmarks/              # 기준선 비교 manifest
│   └── runs/                    # 실행 산출물 (.gitignore 제외)
└── tests/                       # 원장 불변조건·달력·마진 공식·평가 지표 자동 테스트
```

---

## 4. 빠른 시작

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# 1. 불변조건 및 단위 테스트 실행
pytest -v

# 2. v5 공식 Fedwire + USYC 면제 + 풀 우선 체결 기준선 재현 (로컬 data/raw 필요)
python -m finda_perp.experiments.collateral_v5
```

---

## 5. 기존 자료 보존 안내

본 레포에는 통합 연구 방향(`발전방향.jpg`)에 직접 필요한 핵심 엔진·원자료 명세·감사 문서만 선별 이관했습니다. 기존 탐색 실험(노션 본문 A1/A2/B 이벤트 전략, `FINDA_my_design_v2` 장외 추종 알파, `PS-12` SPY/QQQ 매크로, 국내 STO/Hawkes/Cox 원본, 티스토리 초안, 구버전 ZIP)은 기존 작업 디렉터리에 원형 그대로 보관합니다.
