# 통합 교차 감사 보고서 (`gpt-6.2-astra` × `gpt-6.2-sol`)

> 작성일: 2026-12-04 · Orchestrator(Antigravity) + `gpt-6.2-astra`(연구·방법론) + `gpt-6.2-sol`(코드·미세구조·아키텍처)

---

# Part A. 연구 설계 · 논리 · 모순 감사 (`gpt-6.2-astra`)

## 1. 통합 방향성 평가 (발전방향.jpg)

**조건부 채택. 한 달 안에 방어할 수 있는 주제는 ‘같은 거래를 할 때, 언제 현금화할 수 있는 담보가 얼마나 필요한가’이다.** ③은 현물 이익으로 선물 숏의 청산을 즉시 막을 수 없는 사례를 제공한다. ①은 달러·베타 중립이어도 한쪽 종목이 급등하면 증거금이 부족해지는 두 번째 사례다. ④는 그 부족을 *사전에* 예측할 때 가치가 있다. 이 연결은 경제적으로 일관된다. 네 요소의 수익률을 한 곡선에 합치면 어느 요소가 작동했는지 식별할 수 없다. [발전방향 원본](docs/research_design.md)

| 심사 항목 | 판정 |
|---|---|
| 학술적 기여 | **조건부 비용·위험 비교는 성립한다.** 동일 주문, 동일 초기자본, 동일 청산위험 예산에서 대기이자·증거금이자·환매 지연·강제청산의 기여도를 분해할 수 있다. ‘국채토큰이 샤프를 높인다’만으로는 무이자 현금과 이자 자산의 차이를 재확인한 데 그친다. |
| 실증의 중심 | **BTC·ETH ③을 본문 기준실험으로 채택한다.** 곽수진 보고서에서 BTC 1배 샤프는 USDT 1.72, 증거금만 토큰 1.94, 대기자금까지 토큰 3.86이다. BTC 최적 레버리지는 양쪽 모두 4배였다. 출발점은 ‘토큰이 청산을 줄인다’가 아니라 **‘같은 위험을 감수할 때 보수적으로 운용하는 비용이 얼마나 줄어드는가’**다. |
| 주식 perp | **①과 주식 ③은 2026년 외부 적용 사례로 한정한다.** v2의 38종목·194거래일은 독립 표본 5,274개가 아니다. 신규 종목은 대개 5~6개월이고 시장 충격은 여러 종목에 같은 밤 발생한다. v2의 DSR 0.06은 장외 이벤트 추종의 수치다. 신규 ①의 성과는 아직 측정되지 않았다. |
| 한 달의 한계 | **자본 원장 하나, ③ 재현 하나, 주식 ①·④의 사전 고정 검정 각 하나까지 가능하다.** 독립적인 주식 알파 발견, 기관 OES 실거래 가능성, 최적 레버리지 추정까지 결론 내리는 일정은 기각한다. ②는 데이터가 이미 갖춰졌을 때만 추가한다. |

## 2. 자료별 핵심 평가 & 모순 해결

아래 수치는 제출된 보고서·코드·결과표를 대조한 값이다. 이번 심사에서 백테스트 전체를 독립 재실행하지는 않았다.

| 출처·쟁점 | 심사 판정과 정정 |
|---|---|
| **노션·발전방향·v2의 번호 충돌** | 노션 부록 ③은 **장외 가격발견·개장 후 반전**, 발전방향 ③은 **현물 롱–perp 숏 차익거래**다. v2의 ①·②도 각각 이벤트 추종·담보 배치로, 노션의 쏠림·주문흐름과 다르다. 새 레포에서는 `carry`, `crowding_ls`, `orderflow`, `crowding_overlay`로 명명한다. 노션 본문의 A1·A2·B와 원래 부록 ③은 보관한다. [노션 원문](docs/references/notion_perp_design.md) · [v2 §2](docs/references/FINDA_my_design_v2.md) |
| **노션의 휴장 가격·펀딩 설명** | 주식 perp는 **2026-05-16 00:00 UTC**부터 해당 휴장 구간의 고정 지수를 호가 EWMA로 교체했고, 7월 16일 USDT/USD 환산도 바뀌었다. ‘휴장 중 고정 → 청산은 주로 개장 때’라는 전 표본 가정은 폐기한다. 정규장 프리미엄을 쓰는 이유는 동시 체결 가능한 원주 가격을 관측할 수 있어서다. 주식형 기본 이자 성분은 0%이고 정산 간격·캡은 계약별이다. 크립토의 0.01%/8시간과 clamp를 그대로 옮길 수 없다. 장기 보유의 펀딩 효과도 포지션 방향과 실제 지급률에 따라 달라진다. [Binance 지수 규칙](https://www.binance.com/en-PH/support/faq/detail/fe7dcdf24f1943d98b368f5f9f744398) · [TradFi 펀딩 FAQ](https://www.binance.com/en/support/faq/detail/1b88e951ee42414396b0c3a86ba4be4f) |
| **쏠림의 측정과 근거** | 노션의 \(F/S-1\), \((F-S)/F\), 거래소 공식 premium index는 서로 다른 변수다. 미결제약정(OI)은 계약 하나에 롱·숏이 함께 생기므로 증가율만으로 쏠린 방향을 알 수 없다. 달러 OI는 주가 상승만으로도 커진다. ②의 테이커 매수 역시 ‘신규 정보성 롱’을 식별하지 못한다. 장외 perp와 시초가의 상관 0.98도 체결비용 후 반전수익의 증거가 아니다. ①·②는 각각 순위 예측과 순손익으로 검정한다. |
| **곽수진 재현의 범위와 수치 오류** | 논문 기간 양방향·fee-only Low 샤프 BTC **4.29 대 4.30**, ETH **5.57 대 5.83**은 좋은 재현 기준이다. 후속 실험은 자기자본을 현물·선물로 나눈 롱현물 전용 계정이어서 성과의 분모와 거래 집합이 달라진다. ‘유료 구간 차이 0.3 이내’는 BTC Medium **3.69 대 3.38**에서 0.31이다. ‘10배 초과면 음수’도 BTC 15배 **0.19/1.01**과 충돌한다. 2024-03 이후 Low 보유율 약 14%는 기회 축소를 지지한다. 양의 명목수익과 음의 T-bill 초과 샤프는 양립한다. [곽수진 보고서·코드](docs/references/kwak_backtest_summary.md) |
| **곽수진 청산·회계** | 같은 \(L\)에서 헤어컷만큼 더 예치해 진입 시 유효담보를 맞췄다. 청산 횟수 일치는 그 모형의 표본 결과다. 헤어컷 \(h\)가 있으면 \(M/W=1/[1+L(1-h)]\)이고 같은 자본의 명목 노출도 달라진다. BTC는 최적점 4→4배, ETH만 5→3배다. `simulate()`는 신호를 안 봉의 종가에 체결하고, 진입비를 양 레그의 실제 명목별로 차감하지 않으며, 마크 고가 결측을 체결 종가로 채운다. `stats()`의 분자는 초과수익, 분모는 총수익 변동성이다. 다음 체결가·정산 시각·결측 구간·일별 초과수익 샤프로 재검산한 뒤 최적점을 논해야 한다. [보고서 부록 코드](docs/references/kwak_backtest_summary.md) |
| **대기이자·증거금이자·무이자 USDT** | 노션 본문도 대기자금 효과가 클 수 있다고 적었다. 곽수진 결과와 v2의 ‘이자 약 3.4%p, 이벤트 알파 약 0.5%p’는 이 점에서 일치한다. BTC 샤프 **1.72→1.94→3.86**은 채널의 중요성을 보여주지만 샤프 차이를 달러 기여도로 합산할 수는 없다. 무거래 토큰 보유, 거래소 USDT 0%, 외부 대기자금의 동종 Aave 예치, 거래소 BFUSD/RWUSD를 각각 비교한다. Aave 예치금에는 회수 시간이 있고, RWUSD 보상은 현물 계정으로 지급된다. 신호용 차입금리·실제 예치금리·평가용 무위험금리도 별도 열로 둔다. [Binance RWUSD 규정](https://www.binance.com/en/support/faq/detail/6dc685a5e5294ac59b5bf619b1e0dd18) · [BFUSD 규정](https://www.binance.com/en/support/faq/detail/e410cb92ff9a4d56963303b86ea5fed8) |
| **담보 자격·수익률·16% 경계** | USYC·BUIDL의 Binance 기관 장외담보(OES) 지원은 발행사 측에서 확인된다. NVDA·GOOGL 등은 상장 공지에 다중자산 모드 지원도 명시돼 있다. 다만 특정 고객의 OES 신용선, TradFi 계약별 적용, 헤어컷 2%·수탁비 25bp·즉시 증액은 별도 계약조건이다. USTB는 환매 경로를 관측한 자산이다. v2의 **16.3%**는 \(1-2.93/3.50\)으로 계산한 ‘무이자 버퍼+토큰’과 ‘전액 BFUSD’의 단순 이자 손익분기점이다. OES 경계로 쓸 수 없다. 11월 29일 APR을 과거 전체에 고정하거나 상품 출시 전 T-bill을 쓰는 구간은 시나리오로 표시한다. [USYC 기관 지원](https://investor.circle.com/news/news-details/2025/Circles-USYC-Now-Supported-as-Yield-Bearing-Off-Exchange-Collateral-for-Binances-Institutional-Clients/default.aspx) · [BUIDL 기관 지원](https://investors.securitize.io/news/news-details/2025/BlackRocks-BUIDL-Tokenized-by-Securitize-Now-Accepted-as-Collateral-for-Trading-on-Binance-and-Launches-on-BNB-Chain-11-14-2025/default.aspx) · [주식 계약 상장 공지](https://www.binance.com/en/support/announcement/detail/1aa8f5f80e4a4afcab149e653fd3113d) |
| **24시간 리밸런싱·Fedwire·v5 환매** | 곽수진의 24시간 재배분은 정해진 시각에 두 계정 자금을 즉시 합칠 수 있다는 가정이다. BTC 10배 청산은 8시간/24시간/7일 재배분에서 **3/13/39건**이다. 이 숫자는 자금 도착시간 가정에 민감하다. Fedwire는 영업일 기준 전일 21시~당일 19시 ET에 운영한다. T+1은 은행망 자체의 고정 지연이 아니다. Circle은 USYC 즉시 풀 한도 초과분에 T+0/T+1, 일 합산 첫 $1M 수수료 면제를 명시한다. v5의 **풀 우선→잔여분 결제 대기**를 쓰되, 전날부터 알려진 일정에만 T−2 예약을 허용한다. OES도 가용 신용과 추가 담보 승인시간을 구분한다. [Fedwire 운영시간](https://www.frbservices.org/resources/financial-services/wires/fedwire-funds-service-national-settlement-service-operating-hours/) · [Circle 환매 조건](https://www.circle.com/usyc) |
| **v2의 위험·용량 추론** | 주말/평일 역행폭 중앙값 **1.11**은 시간 제곱근 예측 1.96보다 작다. 그러나 99% 분위 비율의 구간 **[0.80, 2.28]**은 1.96을 포함한다. 이 결과로 주말 꼬리 버퍼를 줄일 수 없다. \(k\sigma\)도 확장표본에서는 유리했지만 순차검증 초과율은 **2.1% 대 고정 % 방식 1.4%**다. 실적 6σ·비정기 3σ, 슬롯 $100k, 표본 청산 0건은 해당 야간 전략의 결과다. $1M 슬롯의 충격비용 0 가정은 용량 근거에서 제외한다. \(c=n\ell f_X(k)\)에서 \(\alpha^*\approx c/(n\bar\ell)\)도 일반적으로 도출되지 않는다. 초과손실 함수를 정하고 예상 비용을 직접 최소화해야 한다. [v2 명제 1~5](docs/references/FINDA_my_design_v2.md) · [v2 §7](docs/references/FINDA_my_design_v2.md) |
| **유지증거금·청산 손실** | 크립토의 고정 유지증거금 0.5%, PS-13의 2.5%, v2의 종목·명목별 구간표는 적용 대상이 다르다. 주식 계약 1.5%는 v2 조회 시점의 **청산 수수료율**이다. 격리 증거금 전액 손실은 별도 손실 시나리오다. 둘을 더하면 이중계상한다. 격리·교차·OES를 별도로 계산하고, 구간별 유지증거금과 부분 청산을 재현할 수 없는 기간에는 손실 범위를 제시한다. |
| **v5 증거의 범위** | USTB 714일, USYC 99일, BUIDL 특정 결제 주소의 활성 426일·후속 잔액 0 구간은 서로 다른 관측창이다. 그 주소의 0잔액을 BUIDL 전체 환매 중단으로 해석할 수 없다. USYC 99일 동안 기존 추세전략의 투입 요청은 **0건**, FOMC 전략은 **2건**이었다. ‘부족 0건’이 즉시환매 보장을 뜻하지 않는다. v5에서 발생한 **진입자금 부족**과 열린 선물 포지션의 **강제청산**도 목적변수가 다르다. Hawkes 유의성은 ④의 청산 예측력을 검증하지 않는다. [v5 풀별 결과표](`legacy_v5/table_ps9b_usyc_waiver_and_pool_first.csv`) |
| **PS-13의 표본과 유의성** | **‘CME에 없는 단일주 6개’는 사실 오류다.** SOXL·EWY는 ETF다. 나머지 NVDA·MU·GOOGL·INTC는 CME 단일주 선물 계약 명세에 있고 CME는 **2026-07-27** 단일주 선물을 출시했다. 196일 공통표본에서 1.5배 연환산 수익은 USDT **5.33%**, BFUSD **6.86%**, BUIDL OES **7.02%**다. 비교 대상을 바꾸면 BUIDL 격차는 **1.69%p에서 0.16%p**로 줄어든다. \(p=.0006\)과 \(p=.0746\)은 각각 고정 3.5% T-bill 대비 검정이다. 두 담보의 차이는 짝지은 일별 수익으로 다시 검정해야 한다. H1/H2는 종목별 관측치의 전후반이며 EWY 등은 후반 펀딩이 오히려 상승했다. [PS-13 결과표](`legacy_v5/table_ps13_carry_leverage_collateral.csv`) · [CME 출시 확인](https://investor.cmegroup.com/static-files/49c4ff81-cb24-4efc-842b-e32cfa8b1888#page=8) · [CME 계약 명세](https://www.cmegroup.com/markets/equities/single-stock-futures.contractSpecs.html) |
| **PS-13의 구현** | OES 경로는 사실상 **증거금 이율 교체**다. 헤어컷·신용한도가 없고, 비보유 이율은 모든 경로에서 3.48%다. 14시 이후 영업일 요청도 코드상 마감 전과 같은 다음 영업일에 도착한다. 장외 강제청산에서 원주를 최근 관측 종가로 처분하고, 바스켓 수익은 공통기간으로 자르면서 청산 건수는 각 종목 전체기간을 합산한다. `split_ratio`는 수집 후 사용하지 않고, 펀딩 요약은 모든 관측을 8시간으로 연율화한다. 원주 배당·분할과 perp 특별 펀딩을 대사하고, 상장 전 레코드를 제외해야 한다. 고친 원장으로 재실행하기 전에는 PS-13의 수익·청산 표를 본문 증거로 채택할 수 없다. [PS-13 소스](`legacy_v5/run_single_stock_perp_carry_collateral.py:215`) · [Binance 배당조정 규칙](https://www.binance.com/en/support/faq/detail/7ced719b5e9a4859a1864c2fe657309f) |

## 3. 엔진 ①②③④ 연결 설계

**③은 양 레그의 주문 수량, ①은 종목별 롱·숏 목표, ④는 허용 노출만 출력한다.** 현물·선물·담보·송금 중 자금은 단일 원장이 소유한다. 아래 임계값은 한 달 실험을 위해 제안하는 사전 고정값이다.

1. **③ 현물–perp carry.** BTC·ETH는 곽수진의 \(\rho_t>\kappa c\) 진입, \(\rho_t\le0\) 청산을 그대로 재현한다. 이후 시점의 실제 체결 가능 가격에 현물 \(+q\), perp \(-q\)를 넣는다. 주식 확장은 양 레그를 함께 거래할 수 있는 시각에만 진입한다. 보유 손익은 \(q(\Delta S-\Delta F)+\text{펀딩 수취}+\text{현물 배당}-\text{특별 펀딩 지급}-\text{실제 조달·체결비}\)다. 특별 펀딩이 원자료에 포함되면 한 번만 기록한다. 선물 숏이 야간에 청산되면 원주는 다음 실제 체결까지 잔존한다.
2. **① 횡단면 쏠림과 ②의 한계효과.** 정규장 동시 호가로 \(p_i=(F_i-S_i)/F_i\), 계약수 기준 \(g_i=\Delta\log OI_i\)를 구한다. 노션 원안 \(C_i=[z_{cs}(p_i)+z_{cs}(g_i)]/2\) 하나를 고정하고 ‘상대적 혼잡도’로 해석한다. 상위 20% 숏·하위 20% 롱을 다음 체결창에 넣되 \(\sum w_i=0,\ \sum w_i\hat\beta_i=0,\ \sum|w_i|=1\)을 만족시킨다. 사전 베타·섹터·모멘텀·단일종목 비중을 점검하고 제약을 충족할 폭이 없는 날은 쉰다. ②는 \(I_i=2V_i^{\rm taker\,buy}/V_i-1\)의 **① 조건부 다음 세션 순위 IC와 비용 후 손익**만 검정한다. OI를 중복 가산하거나 같은 표본에서 부호를 뒤집어 채택하지 않는다.
3. **④가 무엇을 예측하는지 고정한다.** 진입 시각 이후 다음 자금 보충 가능 시각 \(\tau\)까지, perp 방향 \(d\in\{-1,+1\}\)의 마크가격 최대역행폭을 \(X_i^d=\max_{u\le\tau}[-d(P^m_{i,t+u}/P^m_{i,t}-1)]_+\)로 둔다. **③과 ①의 숏에는 상승 스퀴즈, ①의 롱에는 급락**이 손실이다. 매일 횡단면 상위 20%는 항상 존재하므로 그 비율로 시장 전체 레버리지를 줄일 수 없다. 대신 각 보유 종목의 \(|C_i|\)가 자기 과거 90분위를 넘으면 해당 목표 노출을 절반으로 줄이는 규칙 하나를 시험한다. ③은 현물·선물을 함께 줄이고, ①은 중립 제약을 다시 맞춘다. BTC·ETH에 주식 신호를 소급하지 않는다. 해당 시장의 OI 이력이 없으면 그 구간은 ④ 검정에서 제외한다.
4. **공통 버퍼와 자본 제약.** 계정 \(a\)의 즉시 가용 담보를 \(A_a=\text{거래소 현금}+\min[(1-h)V_{\rm pledged},\text{승인 신용한도}]+\text{인정 미실현손익}\)으로 둔다. 외부 대기토큰과 송금 중 자금은 도착해야 \(A_a\)에 들어간다. 과거 데이터에서 정한 기준 위험폭 \(q_i=k\hat\sigma_i\)에 대해, 격리 계정은 \(A_i\ge\max(IM_i,\ MM_i+|N_i|q_i+\text{청산비용 준비금})\)일 때만 진입한다. 교차 계정은 같은 시각의 공동 가격경로로 부족액을 계산한다. 같은 종목에 ③·① 주문이 겹치면 실제 계정의 순포지션·체결비를 대사하고, 동일 담보를 두 전략에 중복 배정하지 않는다.
5. **식별 검정.** 고정 주문 경로에서 먼저 **대기이자 on/off × 증거금이자 on/off** 네 경우의 원화 또는 달러 손익과 상호작용을 계산한다. 그다음 같은 초기자본에서 결제 지연과 거래 누락을 허용한 정책 비교를 한다. ④는 **동일 평균 총노출의 고정 축소** 및 변동성만 쓰는 규칙과 겨룬다. 같은 날짜 블록을 재표집해 순초과수익·담보부족액·청산손실·기대손실(ES)의 *짝지은 차이*를 낸다. 평균 노출만 줄여 얻은 개선이면 ④는 탈락이다.

## 4. 새 GitHub 레포 KEEP vs DROP 판정표

| 판정 | 출처 | 새 레포에 남길 범위 |
|---|---|---|
| **KEEP** | 곽수진 `get_data.py`, `replicate()`, `stage1` | `data/`에 BTC·ETH 원자료 명세와 해시, `engines/carry`에 논문 재현, `tests/`에 표 1 기준값. `simulate()`의 중복 원장은 아래 공통 원장으로 교체한다. |
| **KEEP** | v5 `build_usdc_vs_ustb_comparison.py`, `run_v5_review_fixes.py`, `run_shortfall_decomposition.py` | `capital/`에 자본보존 원장·Fedwire 달력·지연·풀 우선 충당·수수료 면제·부족액 분해만 이식한다. v4 동시점 충격을 쓰는 규칙은 제외한다. |
| **KEEP** | v5 3개 토큰 원자료, `run_sgov_breakeven.py`, `run_deadband_sensitivity.py`, 기존 원장 테스트 | `data/manifest`에 시설 주소·활성/비활성 기간·실측/대리값·라이선스를 기록한다. SGOV와 수익형 현금 비교, 버퍼 민감도 각 한 표, 자본보존·중복이자·결제 전 사용 방지 테스트를 남긴다. |
| **선별 KEEP** | v2의 로더·마크/지수·거래심도·구간표·정보시간 분석 | `risk/`에 시점별 계약 규정, 방향별 MAE, 실행비용만 남긴다. 문서가 가리키는 `scripts/t6_*`는 현재 프로젝트의 추적 가능 파일 목록에서 확인되지 않아 원본 확보·해시 검증이 선행돼야 한다. |
| **KEEP / 조건부** | 노션 부록 ①·④ / ② | `engines/crowding_ls`와 `risk/crowding_overlay` 각 하나. ②는 과거 테이커·OI 커버리지가 확보되면 같은 실험 안의 비교 열 하나로 추가한다. |
| **원자료만 KEEP** | PS-13 | 가격·마크·펀딩·기업행위 캐시와 구 결과표의 출처를 보존한다. `No_CME` 라벨, 기존 결제·청산 루프, OES 수익률 순위는 보관 레포로 보낸다. |
| **DROP / 보관** | 노션 A1·A2·B·옛 ③, v2 이벤트 알파, PS-12, PS-10/11 전략 순위, 4개 전략 유형 일괄 실험, Hawkes·Cox·국내 STO·Maple·블로그·구버전 ZIP | 새 연구의 가설·원장·검증에 직접 쓰이지 않는다. 기존 작업은 원위치에 보존하고 새 `README`에 출처를 한 줄씩 연결한다. 새 레포의 결과물은 재현표·효과분해표·위험검정표로 한정한다. |

## 5. 1개월 실행 우선순위 TOP 5

| 순위·기한 | 완료 조건 | 중단 기준 |
|---|---|---|
| **1 · 1~3일** | 계약별 최초 거래시각, OI·테이커·동시 현물·마크 커버리지, CME 상장일, 담보 자격과 금리 이력을 한 표로 확정한다. 홀드아웃 날짜·신호 부호·비용·④ 임계값을 고정한다. | 미관측 OI를 0으로 채우지 않는다. 충분한 횡단면이 없으면 ①·②·④는 탐색 부록으로 내린다. |
| **2 · 4~9일** | BTC·ETH fee-only 재현과 수정 체결모형을 나란히 출력한다. 진입 한 건, 펀딩 한 건, 강제청산 한 건을 수작업 원장과 맞춘다. | 자본보존 또는 정산 시각이 틀리면 샤프·최적 레버리지 비교를 중단한다. |
| **3 · 10~16일** | 대기/증거금 2×2 분해, 무거래 현금운용, 수익형 대조군, 즉시/풀 한도/지연 경로를 같은 자본으로 비교한다. 무이자 대비와 최선의 적격 대조군 대비를 함께 낸다. | 토큰 우위가 무이자 비교에서만 남으면 결론을 **대기자금 운용 효과**로 확정한다. |
| **4 · 17~23일** | 주식 ①의 비용 후 일별 IC·L/S 손익과 방향별 꼬리, ④의 동일 노출·변동성 대조군 대비 차이를 한 번 검정한다. 주식 ③은 ETF를 분리하고 CME 상장 전후를 표시한다. | 소수 날짜·단일 종목 제거로 부호가 바뀌면 알파 주장을 철회한다. 청산 사건이 희소하면 확률 개선 대신 부족액·MAE와 불확실성을 보고한다. |
| **5 · 24~30일** | 고정 규칙으로 시간순 홀드아웃을 실행하고, 깨끗한 환경에서 명령 하나로 핵심 세 표를 재생성한다. 이미 검토한 2026년 구간은 ‘완전 미열람 표본’으로 부르지 않는다. | OES 적용이 끝까지 미확인이면 시나리오 표에만 둔다. ①·④가 모두 탈락해도 **어떤 담보 경로에서, 얼마의 자본으로, 어느 정도의 청산위험을 감당했는지**를 제시하면 본문은 완성된다. |



---

# Part B. 코드 · 바이낸스 스펙 · 레포 아키텍처 감사 (`gpt-6.2-sol`)

## 1. [곽수진 backtest.py 코드 감사]

**`replicate()`는 논문 재현용으로 보존할 가치가 있습니다. `simulate()`의 청산 건수, 담보별 Sharpe, 최적 레버리지는 실행 시계와 계정 원장을 수정한 뒤 다시 산출해야 합니다.** 아래 `L`은 추출된 `backtest.py`의 줄 번호입니다. 원본 `output.txt`에서는 **`L + 172`**입니다. 소스 정적 감사와 수식 반례 검산을 수행했고, BTC·ETH 전기간 성과는 재실행하지 않았습니다. [코드 원본](docs/references/kwak_backtest_summary.md)

| 우선순위·위치 | 결함과 수정안 |
|---|---|
| **P0 · L20–31, 72–84, 132–133, 152–158 — 신호·체결 시각** | CSV `time`은 봉 **시작**이고 `rho[t]`는 봉 **종가**로 계산합니다. `simulate()`는 그 종가를 관측하고 그 가격에 진입·수렴청산합니다. 진입 이전인 해당 봉의 가격 변동까지 수익으로 받지는 않지만, 확정 신호와 동일 종가의 체결을 보장합니다. `replicate().shift(1)`은 직전 포지션에 다음 행 수익을 귀속할 뿐, 그 포지션의 체결 가능성까지 검증하지 않습니다. **수정** `bar_open`, `bar_close`, `available_at`, `decision_ts`, `fill_ts`를 분리합니다. 확정봉으로 신호를 만들고 이후 최초 거래 가능 호가에서 체결합니다. 다음 봉 시가를 쓴다면 체결 전까지 기존 포지션의 갭 손익과 청산 위험을 유지합니다. `t > 0`은 워밍업 및 초기 체결 정책으로 대체합니다. |
| **P0 · L23–31, 45, 104, 118 — 마크와 결측** | `max(mark_high, trade_close)`는 체결가 급등으로 허위 청산을 만들 수 있습니다. 예를 들어 직전가 100, 유효증거금 5, 수량 1, MMR 0.5%, 마크 고가 103, 체결 종가 106이면 마크 기준은 생존하고 현재 코드는 청산합니다. 반대로 누락된 마크 고·저를 체결 종가로 메우면 봉중 위험을 놓칠 수 있습니다. 현물·perp 내부조인으로 빠진 시간의 마크·펀딩도 함께 사라집니다. **수정** 마크 OHLC를 독립 이벤트로 보존하고 롱은 `mark_low`, 숏은 `mark_high`를 사용합니다. 마크 공백은 미관측으로 표시하고 해당 구간의 청산 결과에 불확실성을 남깁니다. 정렬·중복 충돌 검사·양수/유한 가격·OHLC 검증은 결합 전에 수행합니다. |
| **P0 · L117–128 — 펀딩 부호·정산 순서** | 숏의 `+q*F*fr` 부호는 맞습니다. 그러나 `floor("h")` 후 봉 종가 `F[t]`로 지급액을 계산하고, 해당 봉의 청산 판정 **이후**에만 장부에 반영합니다. 먼저 정산된 음수 펀딩은 청산을 유발할 수 있고, 먼저 받은 양수 펀딩은 청산을 막을 수 있습니다. 현 코드는 청산 분기에서 해당 봉 펀딩을 통째로 버립니다. **수정** `cashflow = -signed_qty × multiplier × funding_mark × rate`를 실제 `fundingTime`에 적용합니다. 정산 시점에 보유한 수량, 직전·직후 진출입, 증거금 부족 시 차감 계정, 0% 정산과 데이터 누락, 1/4/8시간 간격 변경을 처리합니다. 같은 봉에서 장벽 도달과 정산의 순서가 불명확하면 양쪽 순서로 범위를 보고합니다. |
| **P0 · L119–124, 128–133 — `Fliq`, `Sliq`, 청산 회수액** | `Fliq=(C+qF_prev)/(q(1+m))`는 **고정 MMR**, `C=M(1-h)+U`가 직전 체결가 기준이며 해당 시점까지의 펀딩·이자가 이미 반영됐을 때 숏의 **마크 장벽**으로 성립합니다. 현재 `Sliq`는 그 장벽에 전 시간 현선비율을 곱해 현물 매도 가격을 만들어 베이시스 급변·갭·레그 지연을 지웁니다. `+h*M`은 헤어컷을 현금 회수권으로 처리하고 `takerF`는 선언만 합니다. **수정** 최초 교차·갭을 마크로 검출하고, 선물 실제 정리 가격과 현물 이후 매도 bid를 각각 모델링합니다. `MM(P)`에 명목 구간·누적 공제액을 반영하고 경계는 `equity <= MM`으로 처리합니다. 선물 잔여액은 실현손익·펀딩·청산 수수료·계약상 회수 규칙으로 정산하며, 부분청산과 격리 전액손실 스트레스는 별도 시나리오로 둡니다. 외부 미담보 토큰은 별도 잔고에 남깁니다. |
| **P0 · L94, 138–158 — 진입 예산·레버리지 정의** | `N`을 증거금 분모와 `1+cS+cF`로 연속 나누면 고정된 현물 기준 단순화에서도 비용 교차항이 생깁니다. 실제 선물 수수료와 증거금 기준은 선물 명목입니다. 현 코드의 실효 선물 레버리지는 진입 시 `L × F/S`이므로 `F/S=1.10`이면 표시 `4x`가 실제 `4.4x`입니다. **수정** 동일 기초수량 `q`라면 `q=W/[S+F/(L(1-h))+cS*S+cF*F]`, `M=qF/[L(1-h)]`로 시작하고 계약 승수·반올림·최소 주문 조건을 적용합니다. `wealth[t]=W`는 진입비를 다음 행으로 미루므로 체결 직후 비용 차감 NAV를 기록합니다. |
| **P0 · L97, 129–146 — 리밸런싱과 결제 지연** | `since_rebal`은 경과시간이 아닌 행 수입니다. 현물·선물·담보를 합쳐 즉시 재배분하고 `U=0`으로 만들어, 미실현이익과 외부 토큰을 즉시 이전할 수 있다고 가정합니다. 비용도 첫 번째 목표 수량에 계산하고 다른 수량을 최종 체결합니다. **수정** 즉시 이전 기준선을 유지하되, 실제 경로는 잔고를 예약하고 `request → settle → credit usable` 이벤트로 처리합니다. 유효 마진에 들어오기 전에는 노출 확대를 제한합니다. 즉시 모델에서도 `V = a*q_new + b*abs(q_new-q)`를 구간별로 풀어 실제 체결 수량에 과금합니다. 여기서 `a=S+F/[L(1-h)]`, `b=cS*S+cF*F`입니다. |
| **P1 · L32–46, 103–107, 117, 149 — 금리 시점과 담보 수익률** | 양방향 `bfill`은 미래 첫 관측을 과거에 퍼뜨리고, 관측일 00:00 UTC 부여는 실제 공표 이전 사용을 허용합니다. Aave `rate`의 단위와 차입·공급 구분도 검증하지 않습니다. DTB3는 할인수익률 계열이며, 전기간 `DTB3-15bp`는 토큰 실현수익률 대용입니다. `idle_in_collateral=True`는 토큰이 없는 과거까지 대기자금 전액에 이자를 붙이고 즉시 매매 가능하다고 가정합니다. **수정** 공표시각 기준 as-of join, APR/APY 단위 검증, `borrow_rate`, `lend_rate`, `rf`, `token_nav_return` 분리, 실제 경과시간에 따른 이자 반영, 발행일·환매한도·전환비·수탁비·디페그를 적용합니다. 자가조달 NAV와 차입조달 전략은 별도 원장으로 계산합니다. [FRED DTB3 시계열 정의](https://fred.stlouisfed.org/series/DTB3) |
| **P1 · L64–86, 101–102 — 재현 수익·수수료** | `pos*(rS-rF+carry)`는 두 레그를 각각 직전 명목으로 표준화한 근사입니다. 고정 수량으로 들고 가는 두 계정 손익과 다르고 `F/S`로 펀딩만 재가중합니다. 양방향에서 같은 `r`로 현금 차입·운용을 대칭화하며, 현물 숏 대차료·담보·가능 수량을 생략합니다. Maker 수수료와 확정 종가 체결을 동시에 가정하면 체결률·스프레드·역선택·헤지 지연이 빠집니다. **수정** 논문 재현 지표를 유지하고 실행 성과는 실제 레그별 수량·가격·금융비용으로 계산합니다. `κc`는 논문의 근사 임계치로 보존하고 실행판에는 왕복 스프레드·충격비용·보유 비용을 포함합니다. [He et al. v7, 식 17–19·Table 8](https://arxiv.org/html/2212.06888v7#S4) |
| **P1 · L49–61, 79–86, 124–130, 150–164, 172 — 성과·경계 조건** | 시간가변 `rf`에서 `ex.mean()/ret.std()`는 초과수익 Sharpe가 아닙니다. 논문 v7의 수수료 표는 **활성시간 수익률**을 `sqrt(연평균 활성시간)`으로 스케일링하며, 현재 코드는 비활성시간에도 `rf`를 빼고 `sqrt(8760)`을 씁니다. 최초 NAV를 누락하면 첫 손실과 MDD가 작아질 수 있고, `8760/n`은 결측 행이 시간을 압축합니다. `Trades=int(transitions/2)`는 미결 거래를 버리며, 시뮬레이션 쪽 `Trades`는 진입 횟수입니다. 강제청산 행은 `active=False`로 남고 마지막 진입·미청산의 정리비가 빠질 수 있습니다. **수정** 초기 NAV, 실제 기간, 일정한 평가 그리드, `ex.std(ddof=1)`, 논문 방식과 전자본 방식의 별도 표, 진입·정상 종료·강제 종료·미결 카운터를 사용합니다. 빈 구간, 1행, 0분산, NAV 0/음수, 잘못된 `L/h/mmr`, 불명 `collateral/tier`, 데이터 공백, 종료 처리에 대한 입력·상태 규칙을 둡니다. 쿨다운은 `next_eligible_ts`로 계산합니다. [He et al. v7, 활성시간 연율화](https://arxiv.org/html/2212.06888v7#S4.SS4) |

**Fedwire와 담보 비교의 해석.** Fedwire Funds는 운영창 안에서 당일 처리할 수 있습니다. T+1은 일부 **환매·자금조달 경로의 지연**으로 설정하고, Fedwire 시간, 펀드 컷오프, 현금 수취, 거래소 입금·신용 반영을 별도 이벤트로 둬야 합니다. 같은 `L`에서 헤어컷만큼 더 예치하면 시작 유효마진을 맞출 수 있으므로, 코드에서 USDT·TT 청산 건수가 같은 결과는 설명 가능합니다. 경제적 비교에는 **동일 자본**과 **동일 초기 노출** 두 실험이 필요합니다. USDT 무이자, 수익형 현금 벤치마크, 마진에만 토큰, 외부 대기자금에만 토큰을 같은 신호로 비교해야 담보 효과를 식별할 수 있습니다. [Fedwire 공식 운영 시간](https://www.frbservices.org/resources/financial-services/wires/fedwire-funds-service-national-settlement-service-operating-hours/) · [Circle USYC 환매 조건](https://www.circle.com/usyc)

**러너·수집기.** 여기부터는 `output.txt`의 절대 줄 번호입니다.

- **`run23.py` 369–385 / `run_sens.py` 387–410.** 레버리지 그리드가 `run_all()`과 서로 다르고, 구간마다 현금으로 다시 시작합니다. 분할구간 리셋과 연속 보유 절단을 구분하고, 공통 설정으로 컷오프와 그리드를 고정합니다. `curves.pkl` 의존성은 실행 ID가 있는 Parquet·JSON으로 옮깁니다. 전체 기간 또는 같은 민감도 표에서 고른 최대 Sharpe는 사후 그리드 최고값으로 표시하고, 선택은 train 구간에서만 합니다. [러너 원본](docs/references/kwak_backtest_summary.md)
- **`get_data.py` 485–542, 544–595, 597–633.** 월 누락이 있어도 성공 처리하고 `close_time`과 체결량을 버립니다. 펀딩 수집은 시간 버킷 중복을 우선 제거하고 API의 `markPrice`와 아카이브 정산주기를 버립니다. 월별 완결 봉과 최신 API 펀딩의 컷오프도 다릅니다. **수정** ZIP 체크섬, 헤더·단위·월별 완결성, 소스 간 펀딩 충돌을 검사합니다. `(symbol, fundingTime)`과 `markPrice`를 보존하고 `startTime/endTime` 및 동일 컷오프로 페이지를 자릅니다. `429/418`, 응답 타입, 진행하지 않는 커서, 캐시 정합성을 처리하고 검증 실패는 종료 상태에 반영합니다. 2025-01-01 이후 현물 아카이브의 µs 변환은 유지합니다. [수집기 원본](docs/references/kwak_backtest_summary.md) · [Binance Public Data](https://github.com/binance/binance-public-data)

## 2. [노션링ㅋ 수식·데이터 스펙 감사 (①②④ 구현 타당성)]

**번호를 먼저 고정합니다.** 브리프의 **③ Arb**는 곽수진의 현물–perp 수렴·캐리입니다. 노션 부록의 **③ 장외 가격발견**은 다음 현물 개장으로 이어지는 예측·반전 실험입니다. ①은 부록의 횡단면 쏠림이며, `FINDA_my_design_v2`의 ① 장외 이벤트 추종과도 구별합니다. v2의 DSR 0.06은 후자에 해당합니다. [통합 브리프](docs/research_design.md) · [노션 부록](docs/references/notion_perp_design.md) · [설계 v2](docs/references/FINDA_my_design_v2.md)

### 수식과 팩터

| 대상 | 판정과 구현 규칙 |
|---|---|
| **ρ · 노션 L265–277 / 코드 L13, 46, 68** | \(\rho=\kappa(F-S)/F+\operatorname{sgn}(\iota-r)\gamma-r\)는 He et al. 식 17과 일치합니다. \(F^*=\kappa S/[\kappa+\operatorname{sgn}(\iota-r)\gamma-r]\)는 적용 구간의 해입니다. \(\iota=r\)일 때 clamp의 평탄 구간은 단일 적정가로 식별되지 않으며, `sign(0)=0`은 규약입니다. `κ=1095`는 논문식 8시간 파라미터를 연율화한 값이고 Low 임계치는 약 `53.217%p/년`입니다. 논문 재현은 Aave USDT·USDC·DAI의 공급·차입 금리와 표본 시작일을 맞춥니다. T-bill 버전은 민감도로 표시합니다. 주식 perp는 배당·원주 대차·USDT/USD·세션·상품별 펀딩 조건을 반영해 별도 추정합니다. [He et al. v7, §4.1–4.2](https://arxiv.org/html/2212.06888v7#S4) |
| **\(r_{\rm perp}\) · 노션 L174–188** | 로그 항등식은 정확합니다. \(b=F/S-1\)일 때 \(\Delta\log F=\Delta\log S+\Delta\log(1+b)\)입니다. \(d(r_{\rm spot}+\Delta b-\sum f)\)는 소변동·거의 일정한 명목의 근사입니다. 선형 perp 1단위당 실제 손익은 \(d(F^{fill}_{out}-F^{fill}_{in})-d\sum_j P^{mark}_j f_j-\mathrm{fees}\)입니다. 수량 변경 시 각 정산의 보유 수량을 곱하고, 수익률의 분모는 진입 명목 또는 자기자본으로 명시합니다. 주식 Arb의 현물 레그에는 배당과 기업행동을 별도 현금흐름으로 넣습니다. [노션 수익 분해](docs/references/notion_perp_design.md) |
| **레버리지 상한 · 노션 L128–141 / v2 L49–55, 78–89** | \(L\le1/(c\,MAE_{99}+m)\)은 유지증거금 명목을 진입가에 고정한 근사입니다. 진입 명목 기준 역행폭 \(a=c\,MAE_{99}\), 고정 \(m\)일 때 정확한 요구 유효마진 비율은 **숏 \(a+m(1+a)\)**, **롱 \(a+m(1-a)\)**입니다. 예시 12%·1%에서 상한은 숏 약 **7.62x**, 롱 약 **7.76x**입니다. 실제 엔진은 스트레스 후 명목으로 구간 \(m\)을 다시 조회하고, 거래소 최대 레버리지·펀딩·수수료·헤어컷·가용 증거금을 적용합니다. v2의 \(k\sigma_d\)는 MAE 분위수의 비교 모형으로 두고, `MAE/σ`를 이벤트·방향·레짐·환매가용시간별로 과거 구간에서 추정합니다. v2 L82에서 \(\alpha\)가 초과확률이면 분위수 표기는 \(q_{1-\alpha}\)입니다. 현물 MAE는 별도 프록시 성적표로 둡니다. [노션 레버리지 규칙](docs/references/notion_perp_design.md) · [v2 MPOR](docs/references/FINDA_my_design_v2.md) |
| **① 쏠림 · 노션 L307, 311** | \((F-S)/F\)는 연구용 베이시스이고 거래소 `Premium Index`는 **impact bid/ask와 지수**로 만든 변수입니다. `basis_trade_index`, `basis_trade_cash`, `premium_index`를 나눠 각자 검증합니다. 종목 간 표준화한 프리미엄과 \(\Delta\log OI_{\rm qty}\)를 결합하되, OI 증가에는 순롱 방향 정보가 없으므로 프리미엄 부호와 OI의 상호작용을 함께 비교합니다. 달러 OI만 쓰면 가격 상승이 OI 증가로 섞입니다. 당시 상장·유동성 기준, 최소 횡단면 수, 0분산·결측 처리, 사전 추정 베타, 달러·베타·섹터 제약, 회전율과 양쪽 펀딩을 적용합니다. **과거 종목별 OI 커버리지가 구현의 선결 조건**입니다. [Binance Premium Index 산식](https://www.binance.com/en/support/faq/detail/360033525031) |
| **② 주문흐름 · 노션 L308** | 완료된 정규장 봉에서 quote 거래량 \(V\)와 taker buy quote \(B\)를 합산해 \((2\sum B-\sum V)/\sum V\)를 계산합니다. 비율의 단순 평균을 피하고 거래량 0일은 미관측으로 처리합니다. `aggTrades`에서는 buyer-is-maker가 `true`이면 공격 주문은 매도입니다. OI 변화·동시 수익률·거래량·유동성을 통제하고, 정규장 마감 이후 체결부터 다음 목표 시점까지의 **순수익률**을 라벨로 씁니다. 단독 ②와 ①에 추가했을 때의 표본 외 증분을 비교합니다. [Binance USDⓈ-M 시장데이터 명세](https://developers.binance.com/en/docs/catalog/core-trading-derivatives-trading-usd-s-m-futures/api/rest-api/market-data) |
| **④ 리스크 오버레이 · 노션 L310, 314** | 높은 양의 쏠림은 **롱의 하락 위험**, 음의 쏠림은 **숏의 스퀴즈 위험**과 방향을 맞춰 검증합니다. 표본 외에서 `P(MAE > buffer)` 또는 조건부 MAE 분위수에 ①이 추가 설명력을 주는지 확인하고, `실제 L = min(고정 기준 L, MAE 상한, 거래소 상한, 가용담보 상한)`을 적용합니다. **고정 L → 변동성/MAE만 → MAE+쏠림**을 동일 체결 조건으로 비교하고, 평균 노출·미체결·추가 회전율·기대손실을 같이 보고합니다. 학습은 시간순 분할과 라벨 기간만큼의 purge를 적용하고, IC는 날짜별 횡단면으로 계산한 뒤 날짜 단위 HAC 또는 블록 부트스트랩을 씁니다. 같은 급변일의 동시 청산은 포트폴리오 스냅샷에서 집계합니다. [노션 부록](docs/references/notion_perp_design.md) |

### 사실관계 정정

- **지수 레짐.** 노션 L89·188·194·311의 장외 고정 서술을 수정해야 합니다. 주식형 TradFi perp는 **2026-05-16 00:00 UTC**부터 일일 정비·주말·휴일의 Fixed Mode를 **호가 기반 Orderbook EWMA**로 변경했습니다. 정규장, 장전·장후의 Fast-Decay EWMA, 오버나이트의 Slow-Decay EWMA도 나눕니다. **2026-07-16 08:00 UTC**의 USDT/USD 환산 변경을 두 번째 경계로 저장합니다. 호가 유래 지수의 자기참조성이 있으므로, ①의 정규장 표본 제한과 부록 ③의 외부 원주 검증에는 여전히 근거가 있습니다. [Binance 변경 공지](https://www.binance.com/zh-CN/support/announcement/detail/53bfc17634f54f2f90666dbc396f5cee) · [TradFi 지수 산식](https://www.binance.com/en-PH/support/faq/detail/fe7dcdf24f1943d98b368f5f9f744398) · [v2 사실표](docs/references/FINDA_my_design_v2.md)
- **펀딩.** 노션 L159–160의 `0.01%/8h`는 일반 크립토 예시입니다. Binance는 **주식 연동 TradFi의 이자 항 0%**, 통상 4/8시간 정산을 명시합니다. 일반 공식의 내부 `clamp(I−P, −0.05%, +0.05%)`와 최종 종목별 cap/floor는 별개입니다. 정산 간격 보정도 적용됩니다. 0% 이자 계약은 clamp 중앙에서 0% 펀딩이 반복될 수 있어, 크립토 논문의 기본금리 정산 비중을 그대로 이전하면 안 됩니다. 실현 수익은 `fundingRate`, 현재 조정 조건은 `fundingInfo`, 과거 조건은 날짜별 공지·스냅샷으로 관리합니다. [Binance TradFi FAQ](https://www.binance.com/en/support/faq/detail/1b88e951ee42414396b0c3a86ba4be4f) · [Binance 펀딩 공식](https://www.binance.com/en/support/faq/detail/360033525031)
- **담보.** 노션 L149의 기관 담보 인정은 OES 시나리오의 근거입니다. 해당 TradFi 계약·계정의 적격성, 헤어컷·수탁비·신용한도는 v2 L377에서도 미확인입니다. v2의 **16%**는 `1 − 2.93/3.50 ≈ 16.3%`라는 당시 **토큰+현금 대 전액 BFUSD**의 이자율 교차점입니다. OES 경로는 수탁비·담보 인정률·신용한도를 별도 계산합니다. v2의 APY/APR 스냅샷을 과거 실현 수익으로 펴지 말고, 가능한 구간은 토큰 NAV·분배 자료, 나머지는 명시한 프록시로 평가합니다. USYC·BUIDL의 24시간 경로는 풀 잔액·자격·전환 및 입금 지연을 적용하며, USYC 일 `$1M` 수수료 면제와 즉시환매 용량을 별개 변수로 둡니다. [v2 담보 사실표](docs/references/FINDA_my_design_v2.md) · [Binance OES 공지](https://www.binance.com/en/square/post/27557690812985) · [Circle USYC](https://www.circle.com/usyc) · [Circle BUIDL→USDC](https://www.circle.com/pressroom/circle-announces-usdc-smart-contract-for-transfers-by-blackrocks-buidl-fund-investors)

### 무료 Binance 수집 경로

아래 선물 REST는 `https://fapi.binance.com`, 현물 REST는 `https://api.binance.com` 기준입니다.

| 사용처 | 정확한 공개 경로 |
|---|---|
| **① 프리미엄·베이시스** | `GET /fapi/v1/premiumIndexKlines?symbol=…&interval=1m`, `/fapi/v1/klines?symbol=…&interval=1m`, `/fapi/v1/indexPriceKlines?pair=…&interval=1m`. `premiumIndexKlines`와 `indexPriceKlines`의 인자 차이를 유지합니다. |
| **①②④ OI** | `GET /futures/data/openInterestHist?symbol=…&period=5m&limit=500&startTime=…&endTime=…`는 **최근 1개월(약 30일)** 제한입니다. `GET /fapi/v1/openInterest?symbol=…`는 현재 스냅샷입니다. 과거는 Binance Vision의 `data/futures/um/daily/metrics/{SYMBOL}/{SYMBOL}-metrics-YYYY-MM-DD.zip`에서 `create_time`, `sum_open_interest`, `sum_open_interest_value`를 읽습니다. REST와 겹치는 구간을 대조하고, TradFi는 종목×일 ZIP 존재·행 유효성·첫 관측일을 확인한 뒤 표본을 확정합니다. 이번 감사에서는 TradFi 전종목 ZIP의 커버리지를 확인하지 못했습니다. |
| **② 거래량·체결** | `GET /fapi/v1/klines`의 quote volume과 taker-buy quote volume. 체결 단위 분석은 `GET /fapi/v1/aggTrades?symbol=…&startTime=…&endTime=…` 또는 Vision `data/futures/um/daily/aggTrades/{SYMBOL}/`. |
| **③ Arb / 부록 ③** | 크립토 현물 `GET /api/v3/klines?symbol=…&interval=1m` + 선물 `/fapi/v1/klines`, `/fapi/v1/markPriceKlines?symbol=…&interval=1m`, `/fapi/v1/fundingRate?symbol=…&startTime=…&endTime=…&limit=1000`. 장외 가격발견은 `/fapi/v1/indexPriceKlines`를 추가하고 **외부 원주 개장가·기업행동·거래소 달력**을 연결합니다. Binance 주식 perp 지수만으로 원주 매매를 재현할 수 없습니다. |
| **④ 청산·공통 메타·실행비용** | `GET /fapi/v1/markPriceKlines`, `/fapi/v1/exchangeInfo`, `/fapi/v1/fundingRate`, `/fapi/v1/fundingInfo`, `/fapi/v1/tradingSchedule`. 현재 호가 수집은 `/fapi/v1/depth?symbol=…&limit=…` 및 `/fapi/v1/ticker/bookTicker?symbol=…`. 공식 `/fapi/v1/leverageBracket`는 **서명된 `USER_DATA`**입니다. 공개 `exchangeInfo`에서 계정별 전체 유지증거금 구간을 복원할 수 없으므로, 날짜가 있는 팀 스냅샷을 사용하거나 구간을 가정으로 표시합니다. |

[Binance USDⓈ-M 시장데이터](https://developers.binance.com/en/docs/catalog/core-trading-derivatives-trading-usd-s-m-futures/api/rest-api/market-data) · [Spot 시장데이터](https://developers.binance.com/docs/binance-spot-api-docs/rest-api/market-data-endpoints) · [Binance Vision metrics](https://data.binance.vision/?prefix=data/futures/um/daily/metrics/) · [계정별 레버리지 구간](https://developers.binance.com/docs/derivatives/usds-margined-futures/account/rest-api/Notional-and-Leverage-Brackets)

## 3. [우리 기존 파일 선별 (KEEP vs DROP 파일 매핑)]

아래는 **새 Git 트리의 이관 규칙**입니다. `KEEP 일부`는 해당 함수·실험 규칙만 옮기는 결정이고, `DROP`은 기존 자료를 원래 위치에 보관하는 결정입니다. `*`는 개별 파일에도 같은 규칙을 적용하는 경로 패턴입니다.

### `alpha final/`

| 원본 | 결정 → 목적지 |
|---|---|
| `README.md`, `.gitignore`, `requirements.txt` | **KEEP 재작성** → `README.md`, `.gitignore`, `pyproject.toml`과 `requirements.txt`. 기존 README의 데이터 출처만 인용하고 주피터 의존성은 기본 설치에서 제거합니다. |
| `docs/FINDA_my_design_v2.md`, `팀원수정/노션링ㅋ` | **KEEP** → `docs/references/FINDA_my_design_v2.md`, `docs/references/notion_perp_design.md`. 정정 사항과 번호 대응은 `docs/research_design.md`에 기록합니다. v2가 열거한 `scripts/t6_*.py` 및 `data/t6_*`는 현재 루트 목록에서 확인되지 않아 재현 입력으로 집계하지 않습니다. |
| `팀원수정/국채토큰담보_무기한선물_백테스트_보고서.docx`, `팀원수정/발전방향.jpg` | **KEEP 내용** → `docs/references/kwak_backtest.md`, `docs/research_design.md`. 이관에는 텍스트·저자·버전·원본 참조를 포함합니다. |
| `docs/{FINAL_PRESENTATION_AND_TEAM_BRIEF.md,TEAM_HANDOFF_GUIDE.md,rwa-liquidity-mismatch-proposal.md,무기한선물_국채토큰담보_프로젝트.docx,선행연구_Fundamentals of Perpetual Futures.pdf}` | **DROP 원본 복제**. 관련 설계 근거와 논문 버전 링크를 새 문서에 인용합니다. |
| `research/rwa_stage2_buffer_lib.py`, `research/rwa_engine/collateral_margin.py` | **KEEP 일부** → `collateral/buffer.py`, `docs/collateral.md`. 전자는 인과적 상태·스윕 스케줄·buffer 정책, 후자는 담보 시나리오와 입력 정의를 참고합니다. |
| `research/experiments/{fetch_rwa_extended_dataset.py,rwa_buffer_depeg_probe.py,rwa_tmmf_redemption_probe.py}` | **KEEP 일부** → `data_sources/token_data.py`. 계약 레지스트리, 로그 파싱, 잔액 추적을 이관하고 보간 타임스탬프는 품질 플래그로 남깁니다. |
| `research/rwa_track3_funding_carry_lib.py` | **KEEP 일부** → `data_sources/binance.py`, `strategies/arb.py`. 페이지 처리와 carry 기준선만 옮깁니다. 일별 펀딩 패널을 시간별 마진 원장에 직접 사용하면 정산 순서가 사라집니다. |
| `research/rwa_track3_institutional_lib.py` | **KEEP 일부** → `evaluation.py`, `strategies/arb.py`. HAC·DSR·블록 부트스트랩과 비용 허들·walk-forward 규칙을 옮깁니다. 기존 시뮬레이터는 비교 원본으로 보관합니다. |
| `research/rwa_track3_credit_multivenue_lib.py`, `research/rwa_track4_tokenized_equity_lib.py` | **KEEP 일부** → `experiments/crypto_stress.py`, `experiments/overnight_discovery.py`. 전자는 위기 재생·타 거래소 검증, 후자는 개장 갭·가격발견 실험만 이관합니다. 신용 몬테카를로 및 기존 페어 전략은 기존 프로젝트에 보관합니다. |
| `research/{__init__.py,rwa_stage1_lib.py,rwa_stage3_portfolio_lib.py,rwa_stage4_extended_lib.py,rwa_stage5_econometrics_lib.py,rwa_stage6_synthesis_lib.py,rwa_stage7_extensions_lib.py}`, `research/experiments/{__init__.py,rwa_rate_spike_probe.py}`, `research/rwa_engine/*`의 나머지 파일 | **DROP 활성 코드 이관**. 기존 스테이지 의존성을 함께 가져오면 포트폴리오·STO·신용 연구까지 따라옵니다. Hawkes와 Cox는 관련 결과·가정만 인용합니다. |
| `run_stage7_extensions.py`, `run_track3_credit_multivenue.py`, `run_track3_institutional.py`, `run_track4_tokenized_equity.py`, `build_review_pack_v5.py` | **DROP** → 새 CLI가 실행 설정·입력·결과 경로를 담당합니다. |
| `tests/{test_rwa_invariants.py,test_rwa_engine.py,test_stage7_extensions.py,test_track3_credit_multivenue.py,test_track3_institutional.py,test_tracks34_fe.py}` | **KEEP 일부** → 기존 불변조건 및 위기 재생·비용·검증 사례를 `tests/`의 목표 모듈별 테스트로 옮깁니다. 날짜가 붙은 `results/`·이전 보고서에 의존하는 assertions와 `tests/__init__.py`는 **DROP**. |
| `results/rwa_extended_dataset_2026_11_23/{extended_facility_daily_buffer.csv,defillama_rwa_yields_daily.csv,nyfed_sofr_effr_2024_2026.csv,treasury_bill_curve_2024_2026.csv,aave_core_usdc_daily_2y.csv,onchain_fund_aum_weekly.csv}`, `results/rwa_track3_institutional_2026_11_24/track3_v2_ustb_proxy_audit.csv` | **KEEP 데이터** → 파일명 유지, 로컬 `data/raw/rwa/`에서 체크섬으로 복원. `DATA_AUDIT_SUMMARY.md`, `dataset_manifest.json`, 관련 `raw/` 온체인 원본 및 `rwa_tmmf_redemption_probe_2026_11_23/raw/*`의 위치·해시도 manifest에 등록합니다. Aave V3 USDC 2년 파일로 논문의 2020–2024 세 스테이블코인 금리를 대체할 수 없습니다. |
| `results/RAW_DATA_MANIFEST.json`, `results/`의 나머지 모든 하위 파일 | **KEEP 메타 일부** → `data/manifests/legacy_inputs.json`. 나머지 생성 CSV/JSON/SVG/보고서와 원자료 복사본은 **DROP Git 이관**. 비교에 쓰는 기존 표는 `results/benchmarks/manifest.json`에 원본 위치·해시로 등록합니다. |
| `notebooks/01_*`부터 `06_*`, `tistory_draft/*`, `.env.alpaca`, `.venv/**`, `.vscode/settings.json`, 캐시·로그·ZIP | **DROP**. 브리프의 `v3/v4/v5.zip`은 현재 루트 목록에서 확인되지 않았습니다. |

기존 `rwa_engine`은 `results/`의 Hawkes·Cox·STO·buffer 산출물을 읽는 집계 계층입니다. 새 공통 원장의 기반으로 가져오면 결과 파일이 실행의 선행 입력이 됩니다. 이관 대상은 필요한 계산과 데이터 계약입니다. [기존 담보 모듈](`legacy_alpha_final/research/rwa_engine/collateral_margin.py:60`) · [기존 결과 의존성](`legacy_alpha_final/research/rwa_engine/risk_analytics.py:60`) · [온체인 데이터 감사](`legacy_alpha_final/results/rwa_extended_dataset_2026_11_23/DATA_AUDIT_SUMMARY.md:7`)

### `scratch/bond_token_ps_backbone/`

| 원본 | 결정 → 목적지 |
|---|---|
| `build_usdc_vs_ustb_comparison.py` | **KEEP 일부** → `collateral/calendar.py`, `collateral/rails.py`, `experiments/collateral_v5.py`. Fedwire 영업일 함수와 일별 현금 배분 기준선을 재사용합니다. 영업일 함수에는 ET 컷오프·DST·경로별 지급시각을 추가합니다. |
| `run_v5_review_fixes.py` | **KEEP 일부** → `experiments/collateral_v5.py`, `collateral/rails.py`. 후행 충격 분해, 이연 진입, USYC 면제, pool-first 규칙을 이관합니다. 일별 버퍼 잔고를 장중 주문 크기의 즉시체결 보증으로 사용하면 안 됩니다. |
| `run_three_token_rail_comparison.py` | **KEEP 일부** → `experiments/rail_comparison.py`. USTB·USYC·BUIDL의 각 관측창과 장기간 프록시를 구별합니다. |
| `run_shortfall_decomposition.py` | **KEEP 일부** → `experiments/collateral_v5.py`. 이자·거래 지연 분해식은 유지하고, 동시점 충격 설정은 스트레스 라벨로 보존합니다. |
| `run_deadband_sensitivity.py`, `run_four_archetype_event_extension.py`, `run_sgov_breakeven.py` | **KEEP 일부** → `experiments/collateral_v5.py`. 순서대로 deadband, 예정 이벤트 T−2 및 표본 시나리오, SGOV 손익분기 실험을 이관합니다. |
| `run_single_stock_perp_carry_collateral.py` | **KEEP 일부** → `experiments/equity_carry.py`. PS-13의 종목·펀딩·현물 배당·지연 가설을 이관합니다. `simulate_two_account_carry()`는 자체 마진 엔진, `fundingTime` 시간 매핑, 확정 현물 종가·perp 동시 체결 및 고정 수익률 가정이 있어 공통 엔진 위에서 다시 재생합니다. |
| `run_binance_equity_perp_macro_events.py` | **KEEP 일부** → `experiments/overnight_discovery.py`. PS-12의 CPI·NFP·FOMC 이벤트 창과 SPY/QQQ 대조를 보조 실험으로 유지합니다. |
| `run_us_sgov_famous_strategies.py`, `run_us_rate_regime_comparison.py` | **DROP 활성 코드 이관**. `table_ps10_*`, `table_ps11_*`는 기존 멀티에셋·금리 국면 벤치마크로 참조합니다. |
| `prepare_v2_cache.py` | **KEEP 일부** → `experiments/collateral_v5.py`의 S0 입력 변환. 원래 절대경로와 캐시 생성 래퍼는 **DROP**. |
| `build_review_package_v4.py`, `build_review_package_v5.py` | **DROP**. ZIP 패키징과 절대경로 수집을 manifest 기반 실행으로 대체합니다. |
| `examples/sample_teammate_event_driven.csv` | **KEEP** → `tests/fixtures/sample_teammate_event_driven.csv`. 합성 입력으로 표기합니다. |
| `cache/{crypto_daily.csv,spy_daily.csv,s0_spot_perp_daily.csv,treasury_etfs.csv}`, `cache/{binance_single_stock_carry,binance_tradfi_macro}/**` | **KEEP 데이터** → `data/raw/legacy_ps/`에 같은 상대경로로 로컬 복원. PS-13 44개, PS-12 84개 캐시를 각각 manifest로 묶습니다. `cache/us_multiasset_etfs.csv`는 **DROP 활성 입력**. |
| `table_ps*.csv`, `table5_mm17_vol_managed_cross_asset.csv`, `teammate_plugin_comparison.csv`, `fig_*.svg`, `__pycache__/**` | **DROP Git 이관**. PS7b·PS9b·PS12·PS13은 `results/benchmarks/manifest.json`에서 원본 해시를 남겨 비교 대상으로 사용합니다. |

`cache/rwa_real_data/`는 **현재 scratch 디렉터리에 없습니다.** 패키저가 ZIP에 넣도록 지정한 경로이고, 실제 러너는 `alpha final/results/`의 절대경로로 폴백합니다. 위 표의 원본 세 파일 `extended_facility_daily_buffer.csv`, `defillama_rwa_yields_daily.csv`, `track3_v2_ustb_proxy_audit.csv`를 manifest에 등록하면 이 의존성을 명시적으로 복원할 수 있습니다. [v5 패키저의 입력 매핑](`legacy_v5/build_review_package_v5.py:145`) · [v5 러너의 경로 폴백](`legacy_v5/run_v5_review_fixes.py:30`)

곽수진 부록의 파일은 `backtest.py` **L64–87 → `experiments/he_replication.py`**, **L89–163 → `engine.py`·`ledger.py`·`margin.py`의 수정 사양**, `run23.py`·`run_sens.py` **→ `configs/crypto_arb.toml`의 실험 설정**, `get_data.py` **→ `data_sources/binance.py`의 수집 규칙**으로 이관합니다. 기존 네 스크립트는 출처 스냅샷으로 보관합니다.

## 4. [새 GitHub 레포 디렉터리 구조 설계]

```text
finda-perp-collateral/
├── README.md
├── pyproject.toml
├── requirements.txt
├── .gitignore
├── configs/
│   ├── crypto_arb.toml
│   ├── equity_factors.toml
│   └── collateral_paths.toml
├── src/finda_perp/
│   ├── __init__.py
│   ├── cli.py
│   ├── schema.py
│   ├── data_sources/
│   │   ├── binance.py
│   │   ├── equities.py
│   │   └── token_data.py
│   ├── strategies/
│   │   ├── arb.py
│   │   ├── crowding.py
│   │   └── orderflow.py
│   ├── engine.py
│   ├── execution.py
│   ├── ledger.py
│   ├── margin.py
│   ├── leverage.py
│   ├── evaluation.py
│   ├── collateral/
│   │   ├── calendar.py
│   │   ├── rails.py
│   │   └── buffer.py
│   └── experiments/
│       ├── he_replication.py
│       ├── crypto_stress.py
│       ├── equity_carry.py
│       ├── overnight_discovery.py
│       ├── collateral_v5.py
│       └── rail_comparison.py
├── data/
│   ├── manifests/
│   │   ├── legacy_inputs.json
│   │   ├── binance_coverage.json
│   │   └── instrument_rules.json
│   ├── raw/
│   └── processed/
├── results/
│   ├── benchmarks/manifest.json
│   └── runs/<run_id>/
│       ├── manifest.json
│       ├── equity.parquet
│       ├── fills.parquet
│       ├── margin_events.parquet
│       ├── collateral_events.parquet
│       └── metrics.json
├── docs/
│   ├── research_design.md
│   ├── data_contracts.md
│   ├── collateral.md
│   └── references/
│       ├── FINDA_my_design_v2.md
│       ├── notion_perp_design.md
│       └── kwak_backtest.md
└── tests/
    ├── fixtures/sample_teammate_event_driven.csv
    ├── test_data_contracts.py
    ├── test_signal_timing.py
    ├── test_execution_ledger.py
    ├── test_funding_and_liquidation.py
    ├── test_collateral_settlement.py
    └── test_leverage_and_evaluation.py
```

| 담당 | 소유 경계 | 완료 기준 |
|---|---|---|
| **곽수진 · ③ Arb** | `strategies/arb.py`, `experiments/he_replication.py`, `execution.py`의 두 레그 체결 | 논문 표본의 명목 수익 재현과 비용 포함 두 계정 NAV를 각각 산출. 두 레그 미동시 체결, 펀딩 경계, 미결 포지션을 검증. |
| **①② 담당 · 횡단면** | `data_sources/binance.py`의 OI·premium·flow, `strategies/{crowding,orderflow}.py`, `experiments/overnight_discovery.py` | 종목×일 커버리지, 정규장 가용시각, 표본 외 IC·순수익, ②의 증분을 제출. |
| **공통 리스크·담보 담당 · ④** | `engine.py`, `ledger.py`, `margin.py`, `leverage.py`, `collateral/` | 동일 신호와 체결 가정에서 고정 L·MAE·쏠림 오버레이 및 담보 경로 비교. 청산 잔여액·환매 예약·주말 갭의 원장 대사. |

전략은 `decision_ts`, 종목, 목표 수량을 반환합니다. 실행 계층은 실제 체결 수량과 가격을 기록하고, 엔진은 마크·펀딩·체결·담보 입금 이벤트를 시각순으로 원장에 적용합니다. `available_at <= decision_ts`를 공통 데이터 계약으로 두고, 청산 가능액과 전체 NAV는 같은 원장에서 조회합니다. 같은 시각의 이벤트 우선순위는 확인된 거래소 규칙으로 설정하고, 순서를 알 수 없는 봉은 스트레스 범위를 기록합니다.

`pyproject.toml`을 의존성 및 CLI의 원본으로 두고 `requirements.txt`에는 고정 실행 버전을 기록합니다. `.gitignore`는 `data/raw/`, `data/processed/`, `results/runs/`, 비밀정보·가상환경·빌드 캐시를 제외합니다. Git에는 설정, 데이터 manifest, 작은 fixture만 둡니다. 실행 manifest에는 **커밋, 설정 해시, 소스 체크섬, 표본 기간, 레짐, 거래비용과 담보 가정**을 남깁니다. 이관 판정과 담당 경계는 감사에서 제안한 설계이며, 기존 파일과 GitHub에는 변경을 적용하지 않았습니다.

