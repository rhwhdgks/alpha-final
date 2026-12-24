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

<a id="token-reports"></a>

## 거래소 담보 지원 이후 USYC·BUIDL의 실제 공표 기록

기존 크립토 5종 입력을 준비한 뒤 `python -m finda_perp.experiments.crypto_token_carry`로 실행한다. [수집·검증 코드](../src/finda_perp/collateral/token_reports.py)는 이더리움 메인넷의 22,500,000~26,326,000 블록을 조회한다. 최초 실행 시 Blockscout 공개 로그를 `data/raw/rwa/eth_reports/`에 보관한다. 조회 URL과 원본 해시, 블록 범위·이벤트를 필터링한 표의 해시를 `results/runs/crypto_token_carry/sources.csv`에 남긴다. 캐시가 더 긴 기간을 담고 있어도 선택 범위는 같다. 1,000행 한도에 닿거나 가격 회차, 평가일 또는 공표 기록이 빠지면 중단한다.

- [Circle의 USYC 이더리움 오라클](https://developers.circle.com/tokenized/usyc/smart-contracts)에서 `AnswerUpdated`의 18자리 가격을 직전 가격으로 나눈 뒤 1을 뺀다. [기존 오라클의 가격 보고](https://help.circle.com/support/en/understand-usyc-pricing?id=kb_article_view&sysparm_article=KB0010576)도 8자리까지 대조한다. 가격 변동에 반영된 펀드 보수를 다시 빼지 않는다. API 내부 시각과 이더리움 블록 시각이 다르면 블록 시각부터 관찰할 수 있다고 본다.
- [BNY의 BUIDL 주당 분배금](https://github.com/BNYMellon/bny-data-on-chain#3-sourcing-data-for-the-blackrock-usd-digital-liquidity-buidl-fund)은 Ethereum A 클래스 2의 `DataUpdated`에서 키 4(평가일)와 키 6(주당 분배금)을 같은 블록·거래 해시로 연결한다. 키 6의 원시 정수를 10억으로 나누고 주당 1달러를 가정한다. 같은 평가일의 동일 분배금은 최초 공표 때 한 번만 쓴다. 값이 다르면 자동 선택하지 않는다.
- **공표와 귀속**. UTC 기준 공표가 들어 있는 시간봉 말에 대기자금과 납입 증거금 원금에 반영한다. 주말치도 한 번에 계상한다. 그 전에 체결된 주문에 소급 적용하지 않는다. 공표가 없는 시간의 이자율은 0이다. 표본 전 마지막 관측은 시작 가격과 날짜 대조에만 쓴다. 검산 달력은 이 기간의 Fedwire 영업일에서 두 피드 모두 2026년 7월 3일, BUIDL은 추가로 2026년 4월 3일을 제외했다. 연율 자료를 보간하는 이전 211일 비교와 입력이 다르다.
- **범위**. 기존 원장의 동적 담보 정책을 유지한다. 담보용 자산에 대한 수익 귀속과 재투자를 모형화하며 실제 수탁계좌별 분배 권리, 지급 지연, 토큰 청약·환매 및 현물 결제 시점을 복원하지 않았다. `reports.csv`는 전일 기준가를 포함한다. `period.csv`의 수익률은 누적, `performance.csv`와 `paired.csv`의 CAGR은 연복리다. [실행 모듈](../src/finda_perp/experiments/crypto_token_carry.py) · [단위·중복·주문 검증](../tests/test_token_reports.py)

<a id="paired-basis"></a>

## 주식토큰·만기선물 가격차 자료와 재현

`python -m finda_perp.experiments.paired_basis`가 공개 원자료 약 1.56GiB를 `data/raw/carry_intraday/`에 캐시한다. [사전 규칙](../src/finda_perp/experiments/basis_protocol.py) · [실행 코드](../src/finda_perp/experiments/paired_basis.py) · [검증](../tests/test_paired_basis.py)

- [Tardis 월초 공개분](https://docs.tardis.dev/downloadable-csv-files/overview)의 [book_snapshot_25](https://docs.tardis.dev/downloadable-csv-files/data-types#book_snapshot_25) 30개를 읽는다. 현물은 binance, 무기한·분기 선물은 binance-futures다. 현물 NVDABUSDT·TSLABUSDT·AAPLBUSDT와 NVDAUSDT·TSLAUSDT·AAPLUSDT를 대응시킨다. [bStocks](https://www.binance.com/en-AE/support/faq/detail/f0c03cd6509a4085b4cce1636f16be38)의 거래소 표시 수량을 기초주식과 1대1로 가정했다. 온체인 원시 수량이나 증권사 주식을 주문하는 경로는 다르다. BTCUSDT·ETHUSDT에는 [9월 25일물](https://www.binance.com/en/support/announcement/detail/39998757afa54c85a80091896cecd62b) 또는 [12월 25일물](https://www.binance.com/en/support/announcement/detail/81092181ec124efea616f591cf335c05)을 붙인다.
- 호가의 마이크로초 단위 수신 시각으로 직전 행을 조회한다. 거래소 시각과 수신 시각 모두 판단 시각 기준 0 이상 1초 미만인 행만 쓴다. 원천에 독립적인 거래소 시각이 없으면 두 필드가 같을 수 있다. 하위 잔량 결측은 최우선 가격 신호를 없애지 않는다. 가중평균 가격은 25단계 내 동일한 수량을 다 소화할 때만 산출한다. 이 조회로 신규 주문 체결이나 거래소 처리 지연을 보증할 수 없다.
- [Binance Vision aggTrades](https://github.com/binance/binance-public-data) 516개는 현물 마이크로초, 선물 밀리초다. 현물에서 매수자가 시장가로 들어온 거래와 선물에서 매도자가 시장가로 들어온 거래를 UTC 초별로 묶고 그 초가 끝난 뒤 읽는다. 각 초에서 현물 최고가와 선물 최저가를 택한다. 관측이 없는 초는 채우지 않는다. 체결 이력과 호가는 따로 집계한다.
- `results/runs/paired_basis/`에 소스 URL과 SHA-256을 담은 `sources.csv`, 호가 기준 `books.csv`, 체결 기준 `prints.csv`, 기준 주문의 후속 검증 여부 `replication.csv`가 생성된다. Binance는 발행 체크섬을 확인하고 Tardis는 로컬 해시를 기록한다. 같은 출력 폴더에 이전 명세가 있으면 바뀐 원자료로 덮어쓰지 않는다.
- 행 단위는 종목·일·수량 조건이다. `paired`는 첫 신호를 낼 수 있는 시간 중 유효한 종목·초, `above`는 기준 초과 종목·초, `both_size`는 양쪽 수량 충족, `above_size`는 해당 수량 가중평균 가격에서의 기준 초과다. `block_*`은 종료 직전까지 포함한 별도 검산이다. 수량 조건을 합산하거나 관측 초를 독립 거래로 세지 않는다.

<a id="equity-funding"></a>

## 주식 펀딩 수취와 CME 주문 규모

`python -m finda_perp.experiments.equity_funding`으로 재현한다. [가설과 수치 고정](../src/finda_perp/experiments/equity_funding_protocol.py) · [계산](../src/finda_perp/experiments/equity_funding.py) · [테스트](../tests/test_equity_funding.py)

- [Binance 펀딩 이력](https://developers.binance.com/docs/derivatives/usds-margined-futures/market-data/rest-api/Get-Funding-Rate-History)에서 NVDAUSDT·TSLAUSDT·AAPLUSDT의 밀리초 정산 시각, 마크가격, 부호 있는 펀딩률, 정규·특별 구분을 읽는다. 동일한 시간대에 두 유형이 모두 있을 수 있다. [배당 조정](https://www.binance.com/en-IA/support/faq/detail/7ced719b5e9a4859a1864c2fe657309f)은 정규 수취와 분리한다. 시각과 정산률을 별도로 반올림하지 않는다.
- [Binance Vision](https://github.com/binance/binance-public-data)의 선물 premiumIndexKlines·markPriceKlines 1분 자료를 쓴다. 분 경계 1초 후부터 볼 수 있다고 가정한다. [12월 3일 장외 프리미엄 변경](https://www.binance.com/en-IN/support/announcement/detail/bdd7d1dc164844eeabcda225b709a9d1) 계수는 공표된 프리미엄에 중복 적용하지 않는다. 종가를 체결가로 쓰지 않는다.
- 호가는 앞의 월초 3일간 바이낸스 무기한선물 9개 파일이다. CME 표준·마이크로 선물은 각각 100주·10주이며 종목별 기호 앞에 S·X가 붙는다. [CME 공보](https://www.cmegroup.com/daily_bulletin/current/Section75_Single_Stock_Futures.pdf)는 갱신되는 URL이다. 2026년 12월 7일자 잠정 제235호 75절에서 읽은 12월물 Globex 거래량과 정산가를 별도 함수에 기록했다. [주문장 재구성 자료](https://www.cmegroup.com/market-data/files/cme-group-market-depth-faq.pdf)는 확보하지 못했다.
- `results/runs/equity_funding/` 아래에 입력 URL 및 SHA-256, 단일 정산·주간·연속 보유, 예측 오차, 반복 판정, 바이낸스 잔량, CME 공보 집계 등 CSV 8개를 쓴다. 공보는 수기 참조이며 해시 목록과 별개다. 정산 API 응답과 Tardis는 로컬 해시, Vision은 발행 체크섬도 확인한다.

<a id="stock-panel"></a>

## 주식토큰 종목 선별 자료

`python -m finda_perp.experiments.stock_panel`은 [고정한 종목표](../data/manifests/stock_panel_universe.csv)를 읽고 공개 자료를 수집·검증한다. [수집](../src/finda_perp/experiments/stock_panel_sources.py) · [분석](../src/finda_perp/experiments/stock_panel.py) · [테스트](../tests/test_stock_panel.py)

- 2026년 12월 12일에 확보한 [Tardis 현물](https://api.tardis.dev/v1/exchanges/binance)·[선물](https://api.tardis.dev/v1/exchanges/binance-futures) 수록 시작일, [거래소 선물 분류와 상장일](https://fapi.binance.com/fapi/v1/exchangeInfo), 12월 11일자 Nasdaq [직접 상장](https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt)·[타 거래소 상장](https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt) ETF 구분을 대조했다. 링크 내용은 갱신된다. 확보한 버전의 분류·일자를 종목표에 보존했다. 생존 종목만 남는 편향과 과거 거래 정지 여부를 완전히 배제하지 못한다.
- 6월 1일 이후 처음 수록된 BUSDT 접미사 후보 125개에서 미국 개별주식 91개, ETF 28개, 그 밖의 후보 6개를 분리했다. 이전 수록분 중 같은 방식으로 미국 주식 계약과 연결되는 쌍은 없었다. BB·QNT·STX에는 BBX·QNTX·STXX 무기한선물을 대응시켰다. ANT·NU는 과거 티커 이력을 주식 상장으로 오인하지 않도록 두 시작일 중 늦은 시각을 썼다. 본표본 중 5개는 필요한 이력을 쌓지 못했다.
- [Binance Vision](https://github.com/binance/binance-public-data)의 5분 지표 6,811개 일별 파일과 프리미엄 지수 시간봉 273개 월별 파일의 발행 체크섬을 확인했다. 14일 평균 명목 OI는 일별 평균의 단순평균이며 매일 288칸 중 286칸 이상과 두 일요일의 마지막 관측이 필요하다. 증감률에는 수량 필드만 쓴다. 직전 7일의 시간봉 168개는 신호용이다. 10~15시 뉴욕 시각에 시작하는 온전한 정규장 시각을 구분하고 노동절·추수감사절과 11월 27일 단축장을 반영했다. 매일 9시 시작 봉은 첫 30분이 장전이므로 정규장 외 그룹에 속한다.
- [FINRA Consolidated Short Interest](https://developer.finra.org/catalog)의 daysToCoverQuantity는 결제일 21일 뒤부터 사용했다. 정정 표시 행과 999 이상 특수값은 제외했다. 시점별 최초 공표본을 복원하지 못해 보조 분석에만 쓴다. 공매도 잔고와 대차 금리는 다른 지표다.
- `results/runs/stock_panel/`에는 입력 해시 3개 표(거래소 아카이브, 정산·공매도 API, 체결 내역), 일별 OI, 종목·주 원장, 범위별 집계, 주별 선택, 짝비교 요약, 주별 순위상관과 요약, 체결량 대조 등 CSV 11개가 생성된다. 과거 API 응답이 수정될 수 있으므로 재수집 시 입력 해시를 대조한다. 원자료와 결과는 Git에서 제외한다.

<a id="fomc-event"></a>

### FOMC 사전발표 BTC 방향성 탐색 (`fomc_event.py`)

- **입력 자료**: [바이낸스 비전](https://data.binance.vision/) 월별 `BTCUSDT` 1분 `klines`·`markPriceKlines`(`data/raw/carry_intraday/`), `data/raw/crypto_arb/BTCUSDT_funding_raw.csv`, `results/runs/crypto_token_carry/period.csv`(현금 목표 `buffer_pct=5.0`, 초기자본 `initial_nav_usd=10,000,000`, `USYC` 464일 `25bp` 수탁비·`2%` 헤어컷 행), [연준 FOMC 일정](https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm).
- **시각 계약**: 뉴욕 시각(`America/New_York`, DST 자동 반영) 기준 전날 `13:43` 시작 분봉 종가로 수량(0.001 BTC 내림)을 확정하고 `13:45` 주문 확정, `13:50~13:54` 5분간 동일 방향 시장가 VWAP으로 진입·청산한다. 두 구간 사이 정확히 3회의 원시 펀딩 정산이 포함돼야 하며 결측·불가능 거래량(`taker_buy > total`)이 하나라도 있으면 중단한다.
- **출력**: `results/runs/fomc_event/`에 `events.csv`(22회 행사·전주 대조군), `summary.csv`(`net`/`stressed` 시나리오 집계 및 `stressed` 기준 `advance` 판정), `sources.csv`(단일 바이트 읽기 SHA-256 해시)를 저장한다. 원자료와 결과는 Git에서 제외한다.

<a id="carry-theory-and-rv"></a>

### 펀딩 이론 완결 · 파생 상대가치 · OI 이벤트 (`carry_theory_audit.py`, `perp_dated_rv.py`, `oi_dislocation.py`)

- **트랙 A (`carry_theory_audit.py`)**: 기존 `data/raw/crypto_arb/` 5종 원시 펀딩·시간봉 패널과 `fred_dtb3.csv`만 사용하며, `results/runs/carry_theory_audit/`에 `breakeven_hurdles.csv`, `timing_decomposition.csv`, `equal_exposure_controls.csv`, `ar1_bellman_performance.csv`, `ar1_bellman_diagnostics.csv`, `inference_suite.csv`, `hansen_spa.csv`, `nav.csv`를 생성한다.
- **트랙 B1 (`perp_dated_rv.py`)**: 바이낸스 비전 월별 `futures/um/monthly/klines/{BTC,ETH}USDT_{210625..260925}/1h/` 아카이브(`data/raw/perp_dated_rv/`)와 로컬 무기한 패널·원시 펀딩을 결합해 `results/runs/perp_dated_rv/`에 `rv_trades.csv`, `rv_summary.csv`, `calendar_trades.csv`, `calendar_summary.csv`, `sources.csv`를 저장한다.
- **트랙 B2 (`oi_dislocation.py`)**: 바이낸스 비전 일별 `futures/um/daily/metrics/{BTC,ETH}USDT/` 5분 OI 아카이브(`data/raw/oi_dislocation/`, 2023.10~2026.10)와 단일 활성 분기물·현물·무기한 시간봉을 결합해 `results/runs/oi_dislocation/`에 `events.csv`, `summary.csv`, `sources.csv`를 저장한다. 원자료와 결과는 Git에서 제외한다.
- **비-펀딩 오버레이 1 (`deribit_vrp.py`)**: `history.deribit.com` 금요일 `[08:00, 10:00)` UTC 옵션 체결(블록·콤보·청산 제외, `[08:00, 09:00)` 관측 / `[09:00, 10:00)` 사후 체결 분리), `deribit.com` 일별 DVOL 및 공식 만기 결제 지수(`get_delivery_prices`)를 `data/raw/deribit_vrp/`에 캐시하고, 로컬 `BTCUSDT`/`ETHUSDT` 시간봉·원시 펀딩·`USYC` 공표 자료와 결합해 `results/runs/deribit_vrp/`에 `cycles.csv`, `summary.csv`, `sources.csv`를 저장한다. `2024-11-22` 이전 33주는 공개 체결 보존 기간 밖(`history_unavailable`)으로 성능 집계에서 제외한다.
- **비-펀딩 오버레이 2 (`rwa_credit_spread.py`)**: DeFiLlama 이더리움 일반 풀 `chartLendBorrow/`(`AaveV3_USDC`, `CompV3_USDC` 차입 APR 및 `totalSupplyUsd`/`totalBorrowUsd`)과 `chart/`(`sUSDS`, `sUSDe` 복리 APY) 일별 시계열을 `data/raw/rwa_credit/`에 캐시하고, 로컬 `DTB3-20bp`·`USYC` 일복리 수익률과 완전 UTC 일력에서 결합해 `results/runs/rwa_credit_spread/`에 `summary.csv`, `sources.csv`를 저장한다. 원자료와 결과는 Git에서 제외한다.
- **현금 버퍼 연구 (`optimal_buffer_study.py`)**: 기존 크립토 현물·선물 시간봉, 원시 밀리초 펀딩, `DTB3-20bp`(공통 `crypto_dynamic_collateral.py` 대용금리 기준; 초기 15bp 표기 정합화) 및 로컬 캐시된 이더리움 `USYC` 오라클 공표 기록(`data/raw/rwa/eth_reports/usyc.json`, 균등발생 민감도 첫 구간 누적수익 보존 포함)을 양단 7일 확장 Fedwire 달력과 결합해 `results/runs/optimal_buffer_study/`에 `buffer_grid_summary.csv`, `paired_bootstrap_mbb30.csv`, `arrival_sensitivity.csv`, `dynamic_buffer_diagnostics.csv`, `liquidation_events.csv`를 저장한다.
- **담보 레일 비교 및 Aave Horizon 한도 감사 (`collateral_rails_comparison.py`)**: 위 동일 시장·`USYC` 입력과 공개 상품 조건(`BFUSD`/`RWUSD`/`LDUSDT`는 비인증 `rateHistory` 부재로 연속 연율 스프레드 시나리오만 적용), `2025-09-12` Aave Horizon 초기 공급 한도(`$1,130만`)·`2025-12-12` LTV 업데이트(`88~90%`)를 결합해 `results/runs/collateral_rails_comparison/`에 6개 표(`account_size_eligibility.csv`, `custody_and_native_spread_sensitivity.csv`, `breakeven_default_probability.csv`, `ledger_implied_breakeven.csv`, `fixed_fee_scale_breakeven.csv`, `aave_horizon_cap_audit.csv`)를 저장한다.
- **전향적 레짐 전환 프로토콜 (`regime_switching_protocol.py`)**: 과거 백테스트 탐색 없이 `2026-12-24 UTC` 이후 전향 운용 로그용 3상태 전환 규칙을 사전 동결한 프로토콜 모듈이다.
