# 데이터 계약 및 Binance 공개 수집 명세 (`data_contracts.md`)

## 1. 공통 인과성 계약 (Zero Look-Ahead)
- 모든 피처·신호·금리 데이터는 **`available_at <= decision_ts < fill_ts`**를 엄격히 만족해야 한다.
- 봉의 `open_time`이 `t`이면 종가·거래량·테이커 체결량은 봉 종료 시각 `bar_close = t + interval`에 확정된다. 확정된 신호는 **그 이후 최초 거래 가능 시점(`fill_ts`)**에 체결한다.
- 거시 금리(`DTB3`, `SOFR`, `EFFR`)는 양방향 `bfill`을 금지하고 공표시각 기준 `as-of join`(`ffill` only)을 적용한다.

## 2. 확인된 바이낸스 주식 무기한(TradFi Perp) 레짐 경계
1. **`2026-05-16 00:00 UTC`**: 일일 정비·주말·휴일 지수가 **Fixed Mode(고정)**에서 **호가 기반 Orderbook EWMA**로 변경됨 (`FINDA_my_design_v2` 1분봉 실측 확인 + Binance 공식 공지).
2. **`2026-07-16 08:00 UTC`**: TradFi 계약 USDT/USD 환산 방식 변경.
3. **`2026-07-27`**: CME 단일주 선물(Single-Stock Futures: `NVDA`, `MU`, `GOOGL`, `INTC` 등 포함) 출시. 따라서 `NVDA·MU·GOOGL·INTC`를 `No_CME`로 라벨링하지 않고, **ETF(`SOXL`, `EWY`) vs 단일주(CME 상장 전/후)**로 분리 표기한다.
4. **펀딩 파라미터**: 주식 연동 TradFi 무기한은 기본 이자 성분 **`0%`** (크립토의 `0.01%/8h`와 다름). 실현 정산은 반드시 `fundingRate` 실측을 사용하고, 조정 조건은 `fundingInfo`로 관리한다.

## 3. 무료 공개 Binance 수집 경로 (`①②③④` 전체 커버)
*(선물 REST: `https://fapi.binance.com`, 현물 REST: `https://api.binance.com`, 아카이브: `https://data.binance.vision/data/`)*

| 용도 | 공개 엔드포인트 / 아카이브 경로 | 주의사항 |
|---|---|---|
| **① 프리미엄 · 베이시스** | `GET /fapi/v1/premiumIndexKlines?symbol=…&interval=1m`<br>`GET /fapi/v1/klines?symbol=…&interval=1m`<br>`GET /fapi/v1/indexPriceKlines?pair=…&interval=1m` | `premiumIndexKlines`(`symbol`)와 `indexPriceKlines`(`pair`) 파라미터명 상이. 정규장 동시 호가만 사용. |
| **①②④ 과거 OI (핵심)** | Vision `futures/um/daily/metrics/{SYM}/{SYM}-metrics-YYYY-MM-DD.zip`<br>*(컬럼: `create_time`, `sum_open_interest`, `sum_open_interest_value`)* | REST `GET /futures/data/openInterestHist`는 **최근 약 30일 제한**. 반드시 계약수(`sum_open_interest`) 사용(달러 OI는 가격 상승 혼입). 미관측일 0 채우기 금지. |
| **② 테이커 주문흐름** | `GET /fapi/v1/klines` (quote vol, taker-buy quote vol)<br>또는 Vision `futures/um/daily/aggTrades/{SYM}/` | 정규장 완료 봉 합산: $I_i = (2\sum B - \sum V) / \sum V$. 거래량 0일은 `NaN`. |
| **③ 현선물 차익** | 현물 `GET /api/v3/klines`, 선물 `/fapi/v1/klines`, `/fapi/v1/markPriceKlines`, `/fapi/v1/fundingRate` | `markPriceKlines`의 `high`(숏)·`low`(롱)를 독립 이벤트로 보존. 결측을 체결 종가로 메우지 않음. |
| **④ 메타 · 호가 · 브래킷** | `/fapi/v1/exchangeInfo`, `/fapi/v1/fundingInfo`, `/fapi/v1/depth`, `/fapi/v1/ticker/bookTicker` | `/fapi/v1/leverageBracket`은 서명(`USER_DATA`) 필요. 공개 `exchangeInfo`에는 전체 구간표가 없으므로 날짜가 찍힌 스냅샷 또는 명시적 구간 가정 사용. |
