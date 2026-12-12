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

<a id="intraday-sources"></a>

## 분 단위 탐색과 주문 규모 검증

기존 5종 시간봉·원시 정산·금리 자료를 먼저 준비한다. 패키지를 설치한 환경에서 아래 순서로 실행한다. 기존 경로를 다시 계산해 주문 수량을 복원한다. 입력 캐시는 `data/raw/carry_intraday/`, `data/raw/funding_8h/` 등 기존 원자료 아래에, 결과는 `results/runs/crypto_intraday/`에 저장한다.

```bash
python -m finda_perp.experiments.crypto_intraday
python -m finda_perp.experiments.intraday_liquidity
python -m finda_perp.experiments.intraday_depth
```

1. [분 단위 입력](../src/finda_perp/experiments/crypto_intraday.py)은 [바이낸스 공개 자료](https://github.com/binance/binance-public-data)에서 2024년 3월~2026년 10월 현물·선물·마크 월별 1분봉 480개와 4월부터의 프리미엄 155개를 체크섬으로 검증한다. 3월은 60분 비용식 준비에만 쓴다. 2025년부터 현물은 μs, 이전 현물과 선물은 ms다. 완성된 봉만 쓰며 프리미엄이 비면 같은 주기의 이후 추정도 보류한다. 분 경계 1초 뒤에 사용할 수 있다고 가정한다. 매매시간표는 해당 UTC 시간 시작 전에 확정한 값으로 둔다. `cycles.csv`는 무신호를 포함하며 `first.csv`의 `observed_*`는 사후 진단용 정산률이다.
2. [주문 규모 대조](../src/finda_perp/experiments/intraday_liquidity.py)는 [현물](https://developers.binance.com/docs/binance-spot-api-docs/rest-api/market-data-endpoints)과 [선물](https://developers.binance.com/docs/derivatives/usds-margined-futures/market-data/rest-api/Compressed-Aggregate-Trades-List) 집계 거래에서 매수자가 메이커이면 공격적 매도, 아니면 공격적 매수로 분류한다. 기존 시간봉 판단과 체결은 `legacy_decision_ts`, `legacy_fill_ts`로 남긴다. `probe_ts`는 기존 시가 경계 1초 뒤의 별도 조회 기준이며 신규 신호의 경우 분 단위 판단 시각이다. `depth.csv`의 0ms는 조회 기준 자체의 호가다. 10·100·500ms는 도착 가정이다. `flows.csv`는 100ms 가정에서 집계 거래량을 원래 주문 수량으로 나눈 비율이다.
3. [가격별 잔량 복원](../src/finda_perp/experiments/intraday_depth.py)은 [Tardis의 매월 1일 공개분](https://docs.tardis.dev/downloadable-csv-files/overview)으로만 수행한다. [가격별 갱신 규격](https://docs.tardis.dev/downloadable-csv-files/data-types)에 따라 초기 스냅숏 이전 행을 무시하고 새 스냅숏이면 재설정한다. 가격별 수량은 대체하고 0이면 제거한다. 같은 수신 시각의 갱신을 모두 반영하고 상위 25단계와 대조한다. `deep_book.csv`에는 공개 자료로 대조 가능한 경우만 남긴다. 잔량과 수신 시차가 이후의 주문 체결을 보증하지 않는다. 자료 제공처가 기록한 수신 시각은 연구자 본인의 실시간 지연 측정값과 다르다.

세 실행의 출처와 SHA-256은 `sources.csv`, `liquidity_sources.csv`, `deep_sources.csv`에서 확인한다. Tardis 해시는 수집본의 로컬 식별자다. 신규 자료의 로컬 압축 캐시는 약 3.6GiB다. 외부 공개 범위가 바뀌거나 체크섬 검증이 실패하면 해당 자료를 임의 가격으로 대체하지 않는다.
