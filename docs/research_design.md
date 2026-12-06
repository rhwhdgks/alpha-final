# 통합 연구 설계안 (`finda-perp-collateral`)

> 기준일 `2026-12-06` · 기준 기관: 비미국 `$10M` 기관(`Reg S`) · 주력 토큰: `BUIDL · USYC`

---

## 1. 핵심 연구 질문 및 모듈 정의

**핵심 질문**
> *24/7 무기한선물(크립토·미국주식)에서 동일한 포지션 신호와 초기자본을 운용할 때, **국채토큰 담보·유동성 버퍼·동적 레버리지**는 (a) 자본의 기회비용(대기자금 vs 증거금 이자), (b) 결제·환매 지연 마찰(Fedwire·온체인 풀), (c) 강제청산 꼬리위험을 어떻게 바꾸는가?*

**비교 범위와 해석 (2026-12-06, 기존 결과 확인 후 명시)**

- 본문은 크립토와 미국주식·ETF의 현물 롱·무기한 숏 캐리를 함께 다룬다. 공통 초기자본과 시장별 진입 신호 아래 고정 배율·VolOnly·쏠림 조절을 비교하고, 자산군별 결과와 통합 결과를 함께 제시한다. 성과가 좋거나 청산이 발생한 종목만으로 전체 표본을 다시 정의하지 않는다.
- 담보 이자는 같은 주문·잔고에서 대기자금과 증거금으로 분해한다. 실제 버퍼 정책은 가용 자금에 따라 체결과 이후 포지션이 달라지므로, 비용 후 기간수익·꼬리손실·청산·자금 부족을 함께 보고한다. 전액 BUIDL 대기와 동일 이체 제약의 무이자 현금은 각각 캐리 운용과 이자 효과를 해석하는 기준이다.
- MSTR·COIN 손익 집중, 축소 주문 거절은 전체 결과가 어디서 나왔는지 밝히는 사후 진단이다. 이를 매매·이체 규칙의 발동 조건이나 종목 편입 기준으로 채택할 증거는 별도로 필요하다.
- 5~10월과 11월 연장은 이미 열람한 표본이다. 이후 검증은 문헌·운용 근거가 있는 비교 규칙, 편입 기준, 비용·결제 가정과 평가 지표를 새 자료 열람 전에 기록한 뒤 평가한다. 기존 표본에서 달성한 최고 수익과 최저 청산 건수는 표본 내 결과로 표시한다.

**투자 유니버스.** 크립토는 BTC·ETH·XRP·DOGE·SOL, 주식은 NVDA·TSLA·MU·GOOGL·INTC·COIN·MSTR와 비레버리지 ETF SPY·QQQ·EWY로 한다. ETF 자체에 내장된 일간 배율이 선물 포지션 배율과 겹치는 것을 피하기 위해 SOXL은 제외한다. 주식 50%를 남은 10종에 각 5%, 크립토 50%를 5종에 각 10% 배분한다. 주문하지 않는 종목도 시장 상태 측정에 쓰는 기존 50종 쏠림 횡단면은 유지한다. 16종 결과를 먼저 봤고 편입 기준은 그 뒤에 변경했다. 외부 운용안의 비레버리지 상품 기준만 차용했으며 토큰화 현물·OI 등 나머지 요건까지 재현한 것으로 해석하지 않는다. [SOXL 발행사 자료](https://www.direxion.com/uploads/SOXL-SOXS-Fact-Sheet.pdf) · [Ethena 주식 베이시스 운용안](https://gov.ethenafoundation.com/t/a-framework-for-the-tokenized-equity-basis-trade/832)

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

1. **전략과 원장**. 같은 자산군의 캐리 진입 신호를 유지하고, 고정 4배·VolOnly·쏠림 규칙으로 양 레그에 주문할 수량을 정한다. 크립토와 주식은 시장별 원장에서 비용·펀딩·청산을 처리한다. 주식 원장은 미결제 매각대금과 현물 매각 대기도 추적한다. 통합 실험은 같은 시간의 NAV·실제 숏 수량·거래소 현금·부족 증거금을 받아 종가 기준 성과를 합산한다.
2. **채널 식별 (`2×2` 고정 주문경로 분해)**:
   - 재투자 피드백을 제거한 고정 주문경로에서 **대기자금 이자(Idle) × 증거금 이자(Margin)** 4개 셀과 **수익형 대조군(`BFUSD` · `RWUSD` · `Aave V3 USDC` · `OES`)**을 함께 비교한다.
   - 핵심 가설: 국채토큰은 강제청산 횟수를 직접 낮추지 않으며, 유휴·저배율 구간의 기회비용(`cash drag`)을 제거해 **보수적 레버리지 구간의 샤프 곡선을 평탄화**한다.
3. **④ 동적 레버리지 식별 검정 (과적합 방지)**:
   - ④는 반드시 **(a) 인과적 동일 평균 총노출 고정 축소(`Fixed CausalExp`)**와 **(b) 단순 과거 변동성 스케일링(`VolOnly CausalExp`)** 두 대조군을 상대로 짝지은 블록 부트스트랩(paired block bootstrap)에서 순초과수익·동시 마크낙폭(`SyncMarkDD`)·기대손실(`ES95`)을 검정한다.
   - 두 대조군에 대한 기준을 통과하지 못하면 쏠림 규칙의 채택을 보류한다. VolOnly 자체의 성과는 고정 4배와 직접 비교한다.

---

## 3. 실증 진행 현황 및 후속 검증 범위

| 단계 | 범위 | 현재 상태 | 주요 결과 요약 |
|---|---|---|---|
| **1단계** | 유동성 버퍼 · Fedwire 달력 (`collateral_v5.py`) | BTC 추세 대조 재현 | 풀 고갈 가정에서 신규 투입 부족 21/45 → 6/45. |
| **2단계** | `carry` P0 수정(`carry_sim.py`) · `2×2` 분해 · Fedwire 청산 검정 · 2026 실측 RWA APY · 5종목 강건성 | **완료** | `BTC 4x` 연 `10.85%` (`SR 3.78`), 대기자금 이자 비중 `94.9%`, Fedwire 지연 시 `BTC 10x`·`ETH 5~10x` 청산 유의 급증 |
| **3단계** | 주식 무기한 횡단면 롱숏·주문흐름·방향성 포지션의 쏠림 조절 | 완료 | 세 모듈 모두 채택 근거 부족. 동일비중 숏에서 VolOnly의 ES95 손실이 쏠림보다 작았다. |
| **4단계** | 기존 11종 주식 캐리·자산군 간 공유 풀 | 재검산 완료 | 주식 VolOnly·2% 버퍼는 CAGR 5.80%, 청산 3건. 같은 제약에서 공유의 분리 대비 CAGR 차이는 BUIDL +0.04%p, USDT +1.93%p. |
| **5단계** | 크립토·주식 캐리의 거래 규모 규칙 × 담보·버퍼 비교 | 본표본·11월 연장 완료 | 쏠림 채택 보류. 15종 VolOnly·2%의 통합 기간수익 2.080%, 청산 3건. 고정경로 BUIDL 추가 이자 중 대기자금 몫 87.37%. |

## 4. 캐리 전략과 담보의 결합 검정 (2026-12-06 연구 브랜치)

현물 롱·무기한 숏의 두 레그를 같은 기초자산 수량으로 유지한다. 각 자산군의 기존 캐리 진입 신호를 유지한 채 주문 규모 정책을 바꾼다. 주식 횡단면 방향성 전략의 오버레이 결과는 이 실험의 근거자료로만 사용한다.

- **주 실험**은 BTC·ETH·XRP·DOGE·SOL과 미국주식·비레버리지 ETF 10종을 각각 동일 초기자본으로 운용한다. 2026-05-16부터 원장을 시작하고 5월 18일 미국 종가부터 10월 30일 미국 종가까지 동일한 종가 간 구간을 비교한다. 통합 사일로는 자산군별 초기 배분 50:50이며 이후 NAV에 따라 비중이 변한다. 이미 검토한 기간을 쓰므로 이번 비교는 회고적이다.
- **비교 정책**은 고정 4배, 과거 변동성 연동 배율(상한 4배, k=5), 고정 4배의 두 레그 명목을 쏠림 극단에서 절반으로 줄이는 정책, 과거 노출로 조정한 고정·변동성 대조군이다. 쏠림은 시장별 횡단면에서 프리미엄과 계약수 OI 로그변화의 z점수 평균이다. 자산별 과거 절대 점수의 확장 P90(이전 유효 관측 30개 이상)을 넘으면 축소한다. 결측 및 준비 기간에는 기본 규모를 적용하고 커버리지를 보고한다. 실현 평균 노출의 잔차도 공개한다.
- **채택 기준**은 공통 날짜를 함께 뽑는 5세션 원형 블록 부트스트랩(2,000회)에서 비용 후 수익, ES95, 동시 마크 역행폭 개선의 95% 구간이 양쪽 대조군 모두에서 유리해야 한다. 동시 마크 역행폭은 전일 미국 종가의 숏 규모를 고정하고 다음 종가까지 공통 시간봉 마크가 숏 계정에 준 최대 손실로 정의한다. 담보계정 스트레스 지표이며 현물 헤지를 포함한 순자산 낙폭은 별도 보고한다. 우월성 미확인 시 수치와 함께 채택을 보류한다.
- **담보 실험**은 2% 거래소 현금과 BUIDL 대기이자를 기본으로 하고 0%·5% 버퍼 및 동일 제약 무이자 현금을 대조한다. 무이자 원장의 주문·수량·잔고를 고정한 대기이자×증거금이자 네 셀은 재투자 없는 귀속액이다. 증거금에 같은 수익률을 적용하는 셀은 기관 담보 인정 시나리오다. 각자 운용과 공유 풀 비교에는 별도의 배분 규칙·정산·회전비용이 들어간다.

11월 연장 검증은 10월 30일 종가 원장을 이어 11월 20일 종가까지 15개 수익구간을 평가했다. 규칙을 재추정하지 않았다. 본표본과 연장분은 모두 과거 자료에 대한 모의 실험이다. [결과와 판정](executive_summary.md)

## 5. 선행연구와 현업 운용에 비춘 평가

2026년 12월 6일 기준. 연구의 중심은 **같은 현물 롱·무기한 숏 주문을 유지할 때, 유동화에 걸리는 시간과 증거금 수요가 현금 보유의 기회비용을 얼마나 바꾸는가**다. 거래 규모 규칙을 바꾸는 실험은 주문이 달라지므로 별도로 해석한다.

| 항목 | 가까운 선례와 적용 범위 | 이번 연구의 판단 |
|---|---|---|
| 크립토 현선물 캐리 | He 등은 무기한선물의 가격·비용 경계를 도출했다. Schmeling 등은 BTC·ETH 선물 캐리와 마진 조달 위험을 분석했다. Ethena도 기초자산을 파생 숏으로 헤지한다. [He et al.](https://arxiv.org/abs/2212.06888) · [Management Science](https://doi.org/10.1287/mnsc.2024.05069) · [Ethena](https://docs.ethena.fi/resources/faq) | BTC·ETH를 본문 기준전략에 둔다. 현물·무기한의 명목을 맞춰도 펀딩 부호, 베이시스, 계정 간 증거금 부족은 남는다. |
| 주식 현물·무기한 캐리 | 2026년 8월 28일 Kairos가 Ethena 위험위원회에 제출한 운용안은 토큰화 주식 롱·같은 기초자산의 무기한 숏을 명시했다. 14일 평균 단방향 OI 2,500만 달러 이상, 펀딩 이력 30일 이상, 상장 기초자산, 비레버리지·비인버스, 같은 거래소의 대응 현물토큰을 요구했다. 9월 25일 Binance 협업이 발표됐다. [운용안](https://gov.ethenafoundation.com/t/a-framework-for-the-tokenized-equity-basis-trade/832) · [분기 보고](https://gov.ethenafoundation.com/t/ethena-s-july-september-2026-governance-update/857) | 우리 현물은 증권사 주식이고 매각대금은 T+1로 정산된다. 토큰형 현물이나 해당 기관의 실현 손익을 복제한 것으로 보지 않는다. 상시 헤지를 기준으로 두고 최근 7일 정규 펀딩 연율 3% 진입 필터의 증분을 표시한다. |
| 변동성 조절·쏠림 | Moreira–Muir의 전월 분산 기반 위험 조절, S&P의 일별 변동성 목표지수는 노출 조절의 선례다. Cederburg 등은 실현 가능한 위험조정 성과 개선에 한계를 보고했다. [Moreira–Muir](https://doi.org/10.1111/jofi.12513) · [S&P DJI 지수](https://www.spglobal.com/spdji/en/indices/multi-asset/sp-500-daily-risk-control-10-index/) · [Cederburg et al.](https://www.sciencedirect.com/science/article/pii/S0304405X2030132X) | 480시간 변동성·5σ 스트레스·4배 상한은 자체 격리마진 설계다. 5σ에 정규분포의 꼬리확률을 부여하지 않는다. 프리미엄과 OI 변화의 동일가중·P90·절반 축소에는 직접 선례가 확인되지 않았다. OI만으로 롱·숏 보유 방향을 식별할 수 없다. |
| 거래소 현금 버퍼 | Kolb·Gay·Hunter는 선물 포지션, 변동성, 기간, 허용 현금고갈확률로 필요 유동성을 계산했다. FSB 권고 4·5·7은 스트레스콜 대응과 필요한 장소·통화·시간에서의 담보 가용성을 요구한다. 영국 연금감독기구의 LDI 조사에서는 2,429개 중 85%가 사전 자산매각계획을 갖고 있었다. [학술 원전](https://rpc.cfainstitute.org/research/financial-analysts-journal/1985/liquidity-requirements-for-financial-futures-investments) · [FSB 최종보고서](https://www.fsb.org/uploads/P101224-1.pdf) · [TPR 표 2·3](https://www.thepensionsregulator.gov.uk/en/document-library/research-and-analysis/market-oversight-how-well-pension-schemes-are-prepared-for-ldi-risk) | 거래소 현금 0·2·5%는 민감도다. FSB는 2%를 지정하지 않는다. 발행사의 고객 환매준비금, 공개 풀 잔고, 데스크가 거래소에 올려놓은 현금은 서로 다른 금액이다. |
| 환매 경로별 가용 시간 | Circle은 공유 Teller의 가용 유동성과 별도로 전용 유동성 서비스를 안내한다. [Circle 운영 안내](https://help.circle.com/support/en/usyc-subscription-redemption-and-functionality-explained?id=kb_article_view&sysparm_article=KB0010561) · [Teller 사양](https://usyc.docs.hashnote.com/overview/subscription-and-redemption) | 거래계좌에서 쓸 수 있는 시각을 경로별로 모델링한다. 개별 데스크의 약정 한도와 실제 입금 기록이 없으면 해당 경로는 조건부 시나리오로 둔다. |

**기존 결과 재평가.** 미국주식 11종에서 VolOnly·BUIDL·2%로 상시 헤지한 CAGR은 6.04%, 초과 샤프 1.88, 청산 3건이었다. 펀딩 필터를 적용하면 5.80%, 1.79, 3건이었다. 주식 배당은 정규 펀딩·배당 관련 특별 펀딩·현물 배당채권으로 나눠 검증할 근거가 있다. Seo 등의 2026년 프리프린트는 배당락 사건과 거래소별 펀딩 방식을 대조한다. [주식 원장 결과](empirical_results_v1.md#31-미국주식etf-11종의-캐리) · [Seo et al.](https://arxiv.org/abs/2610.22839)

외부 운용안에서 레버리지 ETF 배제 조건 하나만 가져와 종목 민감도를 검산했다. 5월 18일~10월 30일 동일 종가 115개 구간, 주식 자산군 내부 동일 초기자본, 이후 비중 변동, BUIDL·2%·동일 신호다. 쏠림 피처의 50종 횡단면은 유지하고 SOXL에 대한 자본 배분만 제외했다. 이는 8월에 공개된 조건을 5월부터 적용한 회고적 진단이다. 10종 전체가 외부 운용안의 나머지 편입 요건을 충족한다는 뜻은 아니다.

| 주식 자산군 | 고정 4배 (기간 순수익 / ES95 / 청산) | VolOnly | 쏠림 |
|---|---|---|---|
| 기존 11종 | 2.597% / 0.1140% / 6건 | 2.584% / 0.0742% / 3건 | 2.317% / 0.1118% / 6건 |
| SOXL 제외 10종 | 2.595% / 0.0791% / 3건 | 2.584% / 0.0783% / 3건 | 2.305% / 0.0739% / 3건 |

분리 계정 구조에서 고정 대비 VolOnly의 청산 차이 3건은 모두 SOXL에서 발생했다. 제외 후 ES95 격차는 0.0008%p였다. 종목별 고정자본으로 다시 계산했고 실현 수익률이나 샤프의 단순평균은 사용하지 않았다. 로컬 입력이 있으면 다음 코드로 같은 종목 제외 표를 재현할 수 있다.

```python
import pandas as pd
from finda_perp.experiments.equity_carry_overlay import run_equity
from finda_perp.experiments.joint_carry_overlay import portfolio_rows, summarize_sleeves

book, _ = run_equity(collateral="BUIDL", buffer=0.02, include_soxl=True)
closes = pd.DatetimeIndex(book.loc[book.is_us_close, "time"].unique()).sort_values()
for policy in ("fixed4", "volonly", "crowding"):
    full = book[book.policy == policy]
    for label, sample in (("all", full), ("ex_SOXL", full[full.symbol != "SOXL"])):
        names = sorted(sample.symbol.unique())
        weights = pd.Series(1 / len(names), index=names)
        panel = sample.set_index(["time", "symbol"]).sort_index()
        days = portfolio_rows(panel, closes, weights, "equity")
        result = summarize_sleeves(days, "equity", policy, "BUIDL", 0.02, 165)
        print(label, policy, result["period_ret_pct"], result["ES95_pct"], result["liqs"])
```

**기존 16종 사건 분석.** 당시 기준 캐리 원장(VolOnly·BUIDL·목표 현금 2%)에서 모형상 목표 증거금 부족액이 가장 컸던 6월 12일 종가 구간과 종목별 강제청산이 기록된 8월 21일·9월 21일 종가 구간을 추적한다. 목표 배율 회복에 필요한 추가 증거금과 유지증거금 위반은 별도 집계한다. 이 날짜들은 사후 원인 분석에 사용했다. 사전에 관측 가능했던 축소 주문 거절도 이 사례를 보고 발견했으므로 독립적인 전략 근거로 집계하지 않는다.

### 문헌 기반 버퍼 비교의 검증 범위

현재 15종 기준 원장에서는 종가별 숏 수량을 고정하고 직전 480시간의 변동성과 다음 예정 미국 종가까지의 시간으로 예산을 산정했다. 각 시점의 총예산을 일치시킨 NAV 비례 대조군과 시간봉 가격 스트레스를 비교했다. 다음 종가까지의 가격 충격과 외부 자금이 실제 도착하기까지의 전체 현금 수요는 측정 범위가 다르다. 아래는 이를 체결·자금 이동까지 포함한 운용 실험으로 확장할 때 필요한 조건이다. [본표본 검산](executive_summary.md#같은-현금으로-가격-충격을-얼마나-감당했나)

1. **버퍼 금액**. 먼저 주문·기존 포지션·위험예산을 고정한다. 결정 시점부터 경로별 다음 자금 도착 시각까지 시나리오별 최대 누적 순현금유출을 구한다. 납부할 마진·펀딩·비용을 더하고 같은 계좌에서 제때 쓸 수 있는 유입만 차감한다. 허용 부족 확률과 스트레스 시나리오를 결과 열람 전에 정한다. 필요한 총액에서 이미 도착한 현금을 차감해 추가 조달액을 구한다. 선택한 분위수·손실허용도는 연구 가정이다. 표본 내 115개 구간만으로 극단 분위수를 추정하기 어렵다면 긴 사전 자료와 별도 충격 시나리오를 함께 보고한다.
2. **현금 배치 시점**. 같은 캐리 주문에서 고정 버퍼와 조달시간 기반 버퍼를 비교한다. 사전 기간에서 평균 거래소 현금 규모를 맞추고 평가 기간의 실제 평균 차이도 보고한다. 자금 부족이 발생하면 연속된 시간봉을 한 사건으로 묶어 종목·계좌별 최대 부족액, 부족 지속시간, 청산 여부, 이자와 조달 비용을 집계한다. 정책 비교에는 부족이 없었던 구간도 포함한다.
3. **자금 경로**. USYC의 일 100만 달러 면제는 가입·환매 합산 수수료 경계다. 공개 즉시환매 가능액, 사전에 약정한 전용 유동성, 표준 환매를 나눠 시각과 한도를 기록한다. USDC 환매 후 USDT 거래계좌나 주식 증권사 현금까지의 도착·전환비용도 반영한다. BUIDL은 본표본 전에 적격 딜러 RFQ 경로가 있었고, 11월 12일 새 시설이 실제 가동됐다. 초기 2,500만 USDC와 2,500만 달러 상당 BUIDL을 구분한다. 거래상대 자격·확정호가가 없으면 경로별 민감도로 둔다. 주식 무기한별 OES 인정 조건·헤어컷도 계약 검증 대상이다. [Circle USYC](https://www.circle.com/usyc) · [USYC 장외담보 지원](https://investor.circle.com/news/news-details/2025/Circles-USYC-Now-Supported-as-Yield-Bearing-Off-Exchange-Collateral-for-Binances-Institutional-Clients/default.aspx) · [BUIDL 딜러 경로](https://investors.securitize.io/news/news-details/2026/Uniswap-Labs-and-Securitize-Collaborate-to-Unlock-Liquidity-Options-for-BlackRocks-BUIDL-02-11-2026/default.aspx) · [11월 시설 개시 공지](https://investors.securitize.io/news/news-details/2026/Securitize-and-Ethena-Launch-100-Million-Liquidity-Facility-for-BlackRocks-BUIDL/default.aspx)

### 2% 목표 버퍼의 근거와 검증 한계

본문의 2%는 종목별 거래소 현금 **목표**이고, 크립토 5종·주식 10종 VolOnly 원장에서 관측한 평균 거래소 현금은 통합 NAV의 1.79%다. 예산을 의사결정 시점마다 같게 맞춘 가격 스트레스 실험에서 나온 평균 2.006%는 또 다른 양이다. 이 평균으로 정적 2%의 적정성을 검증할 수 없다.

본표본 115개 종가 간 구간에서 BUIDL·VolOnly의 비용 후 기간수익률 차이를 비교했다. 아래 구간은 날짜를 세 정책에서 함께 뽑는 원형 5세션 블록 백분위 부트스트랩 20,000회(NumPy default_rng, seed 42)로 구했다. 표본마다 115개 일별 수익을 복리로 연결해 기간수익률을 각각 계산했다. 두 비교에 Bonferroni 보정을 적용해 각 차이의 1.25·98.75 백분위수를 제시했다.

| 2%의 기간 순수익률 차이 | 관측값 | 두 비교에 대한 근사 동시 95% 구간 |
|---|---:|---:|
| 0% 대비 | +0.437%p | [−0.110, +1.416]%p |
| 5% 대비 | +0.839%p | [+0.021, +2.289]%p |

3·10세션 블록에서도 0% 대비 구간은 0을 포함했고 5% 대비 구간은 양수였다. 이 계산은 기존 전략별 일별 수익의 짝을 유지한 표본 내 진단이다. 과거 종목·전략·기간·규칙 선택 전체의 편향을 교정하거나 새 시장 경로에서 주문을 재실행한 결과까지 나타내지는 않는다. 5%는 본표본 청산이 한 건 적었고, 11월 연장분에서는 0%와 2%의 순수익률 순위가 바뀌었다.

검증할 **최적성의 정의**는 ① 비용 후 순수익 최대, ② 미리 정한 유동성 위험 한도를 충족하는 최소 현금, ③ 위험 한도 아래에서의 순수익 최대 중 어느 것을 택하는지에 따라 달라진다. 버퍼의 역할을 직접 검증하려면 ②를 주판정으로 삼고 전액 BUIDL 대비 순수익 및 0%·5% 대비 손익을 함께 제시할 수 있다. 부족 사건은 미리 정한 결제 기한에 도착한 적격 현금으로 충당할 수 없었던 의무 지급액으로 정의해야 한다. 현재 원장의 목표 배율 복원 부족액, 가격 스트레스 예산 초과, 모형 청산은 각각 다른 결과다. 위험 한도와 규칙은 기관의 현금 사용 목적이나 외부 운용 근거로 결정해야 한다. [Kolb·Gay·Hunter](https://rpc.cfainstitute.org/research/financial-analysts-journal/1985/liquidity-requirements-for-financial-futures-investments) · [FSB 권고 2와 4](https://www.fsb.org/2024/12/liquidity-preparedness-for-margin-and-collateral-calls-final-report/)

새 평가 자료를 보기 전에 운용 가능한 버퍼 단위·후보, 조달 경로·시간·비용, 허용 부족 위험, 수익의 경제적 최소 차이, 평가 종료 조건을 기록한다. 최소 버퍼 주장은 2%에서 위험 상한을 충족하는 동시에 더 작은 후보가 한도를 위반한다는 증거가 있어야 한다. 순수익 우위 주장은 사전에 정한 경쟁 후보 전체를 상대로 검정하고, 차이가 작을 때는 정한 허용폭에 대한 비열등성·동등성 검정을 별도로 사용한다. 단순한 유의차 미검출로 동등성을 판정하지 않는다. 필요한 구간 수는 의미 있는 차이, 짝지은 손익의 변동성과 시계열 의존성, 부족 사건의 빈도로 검정력을 산정한다. 기존 5~10월과 이미 열람한 11월은 설계용으로 남긴다. 짧은 표본에서 후보를 촘촘히 늘려 얻은 최고값은 독립 재현을 대신할 수 없다. [White, A Reality Check for Data Snooping](https://www.ssc.wisc.edu/~bhansen/718/White2000.pdf)
