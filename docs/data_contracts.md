# 데이터 계약 및 Binance 공개 수집 명세 (`data_contracts.md`)

## 1. 공통 인과성 계약 (Zero Look-Ahead)
- 모든 피처·신호·금리 데이터는 **`available_at <= decision_ts < fill_ts`**를 엄격히 만족해야 한다.
- [바이낸스 Kline의 종료 시각 필드](https://github.com/binance/binance-public-data#klines-1)를 기준으로, 이번 크립토 시간봉 실험은 직전 봉의 마지막 밀리초(정각 − 1ms)를 모형상 확정·결정 시각으로, 다음 정각을 시가 체결 시각으로 둔다. 예를 들어 14시 봉을 14:59:59.999 UTC에 닫고 15:00:00.000에 체결한다. 마지막 밀리초는 데이터 라벨이며 실제 수신·계산·전송 지연을 측정하지 않았다. 실거래에서 같은 지연으로 체결된다는 보장은 없다.
- 거시 금리(`DTB3`, `SOFR`, `EFFR`)는 미래값으로 결측을 채우지 않는다. 이번 실험의 DTB3는 [연준 H.15](https://www.federalreserve.gov/releases/h15/) 기준으로 관측일 다음 이사회 영업일 16시 15분(미 동부시간)에 이용 가능하다고 가정한다. 시각이 겹치면 최신 관측일을 선택한다. [2020년 12월 24일 공표 연기](https://www.federalreserve.gov/newsevents/2020-december.htm)를 포함한 이사회 휴무와 Fedwire 휴무는 별도 처리한다. 공표 지연을 반영한 최종 관측값이며 당시 데이터 빈티지와 전송 시각까지 복원하지 않았다.

### 크립토 5종 원장 재현에 필요한 파일

경로는 저장소 루트 기준이다. `{symbol}`은 BTCUSDT, ETHUSDT, SOLUSDT, XRPUSDT, DOGEUSDT다.

| 로컬 입력 | 처리 규칙 |
|---|---|
| `data/raw/crypto_arb/{symbol}_hourly_panel_*.csv` | [파일명과 시작점](../src/finda_perp/experiments/carry_robustness_and_empirical.py)의 종목별 원시 이력부터 2026년 10월 말까지 연속 시간봉을 사용한다. 평가가격 보완은 원시 거래 가능 여부와 분리한다. He에는 직전 원시 현물·선물 종가가 모두 필요하다. |
| `data/raw/crypto_arb/{symbol}_funding_raw.csv` | 평가 구간에 시간봉의 펀딩 발생 시각, 금리 및 정산 가격을 대조한다. 이 표본은 펀딩 발생 시간당 1건이다. 원시 마크가 비어 있으면 패널의 정산 가격, 같은 시간의 마크 시가, 선물 시가 순으로 보완한다. 원시 시차는 UTC 정각부터 밀리초 단위로 계산한다. |
| `data/raw/crypto_arb/fred_dtb3.csv` | `date`와 소수 단위 `dtb3`를 사용한다. OU 추정 전 기간과 공표 지연을 포함해야 한다. |
| `data/raw/rwa/defillama_rwa_yields_daily.csv` | `pool_label=BUIDL_eth`의 `apy_pct`를 하루 늦춰 시간당 유효수익률로 환산한다. 이용 가능 시각 이후 최대 4일까지만 사용한다. |
| [유지증거금 구간표](../data/manifests/binance_mmr_brackets_snapshot.json) | 2026년 12월 10일의 현물 연계 선물 5종 구간을 전 기간에 소급 적용한다. |

원시 펀딩의 시각 민감도는 시간봉 일괄 정산(`hour_pre_open`), 이벤트 가격으로 정각 선정산(`event_pre_open`), 같은 이벤트 가격으로 양수 시차만 시가 주문 뒤에 정산(`raw_ms_offset`)을 비교한다. 7일 신호는 직전 봉까지 완료된 정산만 사용한다. 세부 결과는 [실증 요약](executive_summary.md)에 있다.

## 2. 확인된 바이낸스 주식 무기한(TradFi Perp) 레짐 경계
1. **`2026-05-16 00:00 UTC`**: 일일 정비·주말·휴일 지수가 **Fixed Mode(고정)**에서 **호가 기반 Orderbook EWMA**로 변경됨 (1분봉 실측 확인 + Binance 공식 공지).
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
