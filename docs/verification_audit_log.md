# 검증 · 회계 · 방법론 감사 및 수정 기록 (`verification_audit_log.md`)

> 최종 갱신: `2026-12-12` · 대상 모듈: `strategies/common_capital.py`, `experiments/crypto_dynamic_collateral.py`, `experiments/crypto_conference_validation.py`, `strategies/carry_sim.py`, `strategies/equity_carry_sim.py`, `tests/test_crypto_dynamic_collateral.py`, `tests/test_common_capital.py`
> §1–3은 12월 5일의 감사 기록(당시 34개 테스트 통과)이다. 12월 6일 원장 변경과 재실행 범위는 §4에 기록했다.

본 문서는 `VolOnly / VolCap4` 동적 레버리지, 두-계정 거래소 현금 버퍼 프론티어, 청산 사건 원장 및 현물 매각 지연 민감도를 구현·검증하는 과정에서 식별된 **코드·회계·통계 P0/P1 결함**과 **수정·회귀 테스트 결과**, 그리고 **보고 가능 주장 범위(Claim Guardrails)**를 기록한다.

---

## 1. 1차 감사: `VolOnly / VolCap4` 및 Fedwire 달력 검증 (v1 → v2)

| 등급 | 식별 항목 | 진단 내용 | 적용된 수정 및 검증 |
|---|---|---|---|
| **P0** | **`FriPre` 장기 휴장 오인** | `open[t] and not open[t+1]` 조건이 금요일·연휴뿐 아니라 평일(월~목) 매일 `19:00–21:00 ET` 2시간 정비 구간까지 포착해 매일 배율 축소 및 추가 리밸런싱을 유발함. | `build_fedwire_preclose_mask(..., min_closure_hours=12)` 구현으로 연속 휴장 `12시간` 이상인 주말·연휴 직전 개장 봉만 선별. 회귀 테스트 `test_fedwire_hourly_mask_spring_dst_and_long_closure_preclose` 추가. |
| **P0** | **봄 DST 토요일 밤 가짜 개장** | `America/New_York` tz-aware 타임스탬프에 `+ Timedelta(days=1)`을 더해 봄 서머타임 전환 직전 토요일 밤(`2024-03-10 04:00 UTC`, 뉴욕 토 23시)이 월요일 00시로 넘어가며 가짜 개장 1시간이 발생함. | `build_fedwire_hourly_mask`를 현지 달력 날짜(`pd.to_datetime(et_dates) + Timedelta(days=1)`) 연산으로 교체. `2024-03-10 04:00 UTC == False` 회귀 테스트 추가. *(표기: 전기간 19시 ET 마감 기준 시간봉 단위 Fedwire 가용성 근사)* |
| **P0** | **`Post` 구간 Fedwire 역전 혼입** | `Post_24.03_26.10`에서 `TT_Idle_Fedwire Fixed_4x`(6.03%, 청산 3건)가 `TT_Full_Ideal`(5.36%, 5건)을 앞선 원인을 `h=2%→0%` 및 진입/보충 차단으로 분해한 결과, 청산 2건 감소는 `2024-11-17` 일요일 `XRP` · `2024-11-11` Veterans Day `DOGE` 진입을 우연히 건너뛴 효과였음(`2024-11-01~12-03` 제외 시 동일 `h=0%`에서 `Ideal 5.55% > Fedwire 5.51%`). | `CollateralSpec.fedwire_block_entry` 옵션을 분리해 동일 `h=0%` 3개 레일(`TT_Idle_Ideal`, `TT_Idle_Fedwire_RebalOnly`, `TT_Idle_Fedwire_Both`)을 기본 비교쌍으로 재구성하고 `Post_ExNov24` 사건 제외 민감도 추가. |
| **P0** | **`XRP -18.52%` 봉 원인 규명** | `2021-02-01 11:00 UTC` `XRP` 사건의 `1.755x`는 9시간 전 진입 목표였으며 사건 봉 시가 실효 레버리지는 이미 `24.7x`였음. 손실 `-18.52%` 중 `-14.60%p`는 봉 중 선물 숏 청산 뒤 다음 봉 시가(`0.61516`)까지 현물 롱을 보유하며 발생한 현물 반락 손실, `-3.92%p`가 잔여 선물 계정 소멸임(무비용 장벽 환급 민감도에서도 회복 `+0.50%p`에 불과). | "저배율 몰수 역설"이라는 일반화를 폐기하고, 청산 사건 원장(`liq_events`)과 현물 매각 시점 민감도(`next_bar_open` vs `barrier_synced`)를 명시적 실험 모듈로 분리. |
| **P0** | **대조군 누락 및 날짜·ES95 정합성** | `VolCap4`의 구간별 `MatchFix` 대조군 누락, EW5 수익(`2,222`일)과 청산(전 기간 합산)·`Passive_TT`(`1,525`일) 날짜 불일치, `ES95` 관측값(`<= quantile`)과 부트스트랩(`floor(0.05n)`) 꼬리 정의 미세 불일치. | 5종목 공통 날짜(`Full 2,222 / Pre 1,258 / Post 964 / Post_ExNov24 931`) 완전 정렬, 엄격 외표본 `MatchFixPreCalib`(`Pre` 보정 후 `Post` 고정) + 사후 진단 `MatchFixInSample` 추가, 관측·부트스트랩 `ES95` 동일 `floor(0.05n)` 공식 통일, EW5 직접 5일 원형 블록 부트스트랩(2,000회) 구현. |

---

## 2. 2차 감사: 두-계정 거래소 버퍼 프론티어 · 매각 민감도 검증 (v2 최종)

| 등급 | 식별 항목 | 진단 내용 | 적용된 수정 및 검증 |
|---|---|---|---|
| **P0** | **pandas 3.0 시간단위 호환성 결함** | `times.astype("int64")`는 pandas 2.x에서 나노초(`ns`)이나 pandas 3.0 기본 파싱(`datetime64[us, UTC]`)에서는 마이크로초(`us`)가 되어 리밸런싱·쿨다운·연환산 기간이 1,000배 왜곡될 수 있음(현재 실행 환경은 `pandas 2.3.3`으로 기존 산출물 정상). | `times.astype("datetime64[ns, UTC]").astype("int64")`로 명시 통일, 매니페스트에 `pandas_version` 기록, `datetime64[us, UTC]` 입력 동치성 회귀 테스트 `test_pandas_microsecond_timestamp_unit_safety` 추가. |
| **P0** | **버퍼 0% 대조군 규칙 불일치** | `Buf_0pct`만 단일 현금계정(`use_two_bucket=False`)으로 실행되어 휴장 중 수량 리밸런싱·현금 귀속 규칙이 `Static`/`DynBuf`(`use_two_bucket=True`)와 혼입됨. | `simulate_carry_p0_fixed(..., force_two_bucket=True)` 추가 후 동일 규칙 대조군 `Buf_0pct_TwoBucket`으로 전면 재실행. `DynBuf_5/10pct` vs `Static_5/10pct` 직접 짝지은 부트스트랩 추가. |
| **P1** | **구간별 버퍼 운영지표 복사 오류** | `AvgExCashBuf_pct`, `BufferRescues_5A`, `RebalDelayEp_5A`를 전 기간 요약값에서 `Pre`/`Post` 행에 복사하고 있었음. | 시간봉 `out_df`에 `buf_rescue`, `rebal_delay_start` 플래그를 기록해 `Full / Pre / Post / Post_ExNov24` 구간별로 독립 집계. |
| **P1** | **`DynBuf` 표본 경계 및 결측 봉 미재시도** | 잘린 주말 끝 구간 입력 시 휴장 길이가 짧게 계산되고, 목표 전환 봉의 가격 결측 시 다음 개장 봉에서 전환이 재시도되지 않음. | `build_fedwire_preclose_mask`·`build_dynamic_buffer_schedule` 달력 그리드를 양방향 `±120h` 확장하고 `applied_buf_target` 추적으로 결측 봉 다음 유효 개장 봉 재시도 구현. 회귀 테스트 `test_dynbuf_sliced_weekend_boundary_and_missing_bar_retry` 추가. |
| **P1** | **청산 원장 실제 매각 시점 일치** | `liq_events`가 직후 봉 시가(`S_open[t+1]`)를 미리 기록해 직후 시가 결측·표본 종료 시 실제 매각 집행과 어긋날 수 있음. | `pending_liq_event_idx` 추적으로 실제 현물 매각이 체결되는 봉에서 `spot_unwind_time`, `spot_unwind_price`, `spot_unwind_fee`를 기록. 회귀 테스트 `test_same_rule_two_bucket_zero_buffer_control_and_actual_unwind_ledger` 추가. |
| **P1** | **5종목 완비 검사 및 `Passive_TT` ES95** | 패널 파일 일부 누락 시에도 `EW5`가 조용히 축소 실행될 수 있고, `Passive_TT_NoTrade`의 `ES95`가 `0.0`으로 고정돼 있었음. | 두 실험 스크립트 모두 5종목(`BTC·ETH·XRP·DOGE·SOL`) 완비 검사 추가, `Passive_TT` `ES95`를 전략과 동일한 `_consistent_es95_loss` 함수로 산출. |

---

## 3. 12월 5일 원장 감사 기록

아래 표에는 당시 교정 내용과 그 시점의 측정값을 보존했다. 특히 12회 반복 후의 자금보존 판정과 청산 0건은 12월 6일 재감사에서 갱신했다. [당시 커밋의 감사 문서](https://github.com/rhwhdgks/alpha-final/blob/9a0357c/docs/verification_audit_log.md)

| 등급 | 식별 항목 | 진단 내용 | 적용된 수정 및 검증 |
|---|---|---|---|
| **P0** | **마감 봉 `15:00–16:00 ET` 청산 순서 역전** | `16:00 ET` 종가 진입·리밸런싱·퇴장 이후에 같은 봉의 `M_high` 청산을 검사해 기존 숏이 봉중 청산을 회피(`Fixed5x`의 숨은 `MU` 청산 등)하거나 신규 종가 진입이 직전 고가로 오청산될 수 있었음. | 시간봉 내 순서를 **시가(`15:00`) → 봉중 `M_high` 청산(기존 포지션) → 종가(`16:00`) 체결**로 재배치. 수정 후 고정 배율(`3x/4x/5x`)의 청산이 정확히 드러나며 `Fixed5x` 수익률 우위가 역전(`6.03%→1.31%`, 14청산). 회귀 테스트 `test_closing_bar_intrabar_m_high_precedes_close_execution` 추가. |
| **P0** | **SEC `T+1` 현물 정산 및 배당 미수금 미반영** | 미국 현물 매각대금과 배당이 당일 즉시 가용 현금(`exchange_cash`·`idle_tt`)으로 전환되어 당일 바이낸스 보충·재투자에 사용될 수 있었음. | 단독 원장에 `unsettled_spot_queue`(다음 미국 영업일 `T+1` 만기, 무이자)와 `div_receivable_queue`(`T+15d` 만기, 무이자) 도입. 공유 풀에도 주식 축소·퇴장액의 `T+1` 1영업일 대기(`AvgUnsettledTransit_pct = 5.77%`) 반영. 회귀 테스트 `test_t_plus_1_spot_settlement_and_dividend_receivable` 추가. |
| **P0** | **청산 후 현물 매각 시각 및 `pending_unwind` 누락** | `15:00 ET` 시가 갭·펀딩 청산 시 당일 `16:00 ET` 매각이 누락되고, 공유 풀이 `active=False`인 미매각 현물(`pending_unwind`)을 즉시 0비중 처리할 수 있었음. | 시가 갭·펀딩 청산(`15:00 ET`, MOC 컷오프 전)은 당일 종가 매각, 봉중 `15:00–16:00` 청산은 다음 정규장 종가 매각으로 분리하고, 공유 풀에서 `pending_unwind` 슬리브를 동결 보존(`held = active \| pending_unwind`). 회귀 테스트 `test_open_gap_liquidation_on_us_close_day_unwinds_same_day_close` 추가. |
| **P0** | **공유 풀 고정점 `T+1` 대기·수수료 현금보존 & 드리프트 회전율** | 초기 구현이 목표비중 차분만 반영해 가격 드리프트 회전율·실제 `low` 크립토 요율(`2.43bp`)을 반영하지 못했고, 1차 수정본에서도 비중 축소 전 `transit_i` 확정 및 NAV 외 차감으로 암묵적 차입 가능성이 잔존함. | 단조 고정점 반복(`12회`)으로 `w_tot + w_idle_tt + w_extra_buf + transit_i + fee_i == 1.0`을 기계 정밀도로 수렴시키고, `FEE_TIERS["low"]`(`2.43bp`)·실제 배치 명목 스케일·드리프트 비중을 반영. 회귀 테스트 `test_shared_pool_drift_fees_t_plus_1_transit_and_actual_ex_cash` 추가. |
| **P0** | **공유 풀 `2%` 버퍼 환상 및 `BUIDL vs USDT` 제약 혼입** | 공유 풀이 실제 소진된 슬리브 거래소 현금(`1.1~1.9%`) 대신 상수 `2.0%`를 보고했고, `USDT` 비교에서 Fedwire 제한 해제·고정배율(`Fixed4x`)이 혼입됨. | 실제 슬리브 가중 `ex_cash` 보고(`Actual_AvgExCash_pct = 1.33%`), 동일 Fedwire 제약 대조군 `USDT_SameFedwire_All11Eq`(16종 전 시간봉 활성경로 불일치 `0건` 검증)와 현실 대조군 `USDT_NoFedwire_All11Eq`(주식·크립토 모두 `fedwire_delay=False`) 분리, `W3_END`를 최종 미국 종가(`2026-10-30 19:00 UTC`)에 일치시킴. |
| **P0** | **pandas 3.0 `merge_asof` 시간단위 정규화** | `equity_carry_sim.py`와 `carry_robustness_and_empirical.py` 로더에서 정수 밀리초·문자열 파싱 키를 단위 통일 없이 `merge_asof`에 전달함. | 두 로더의 모든 조인 키를 명시적 `datetime64[ns, UTC]`로 통일하고 단위 테스트에서 `dtype == "datetime64[ns, UTC]"` 검증 추가. |
| **P1** | **바이낸스 `rateType` 명시 분리 · 이벤트별 펀딩 정산 · 7월 3일 연휴 버퍼** | `first` 휴리스틱 대신 원자료 `rateType == "Regular"`로 정규 신호를 분리하고, 동시간 복수 마크(`NVDA` 등)의 `sum(fundingRate × markPrice)` 실현 정산과 `7/3` NYSE 휴장 전 동적 버퍼 상향을 반영함. | `load_equity_carry_panel` 및 `simulate_equity_carry` 반영 완료. `Dynamic_Shared_Pool_Weekly` 주간 재배분 민감도 및 매니페스트 재현 메타데이터(`git_head`, `first/last_us_close_ts`) 추가. |

---

## 4. 12월 6일 Window 3 재감사

| 감사 항목 | 현재 처리 및 검증 |
|---|---|
| 사전 주문 수량과 T+1 가용자금 | 구버전 대표 설정에서 종가 재조정 직후 1,002건 중 148건이 선물 계정 실효 4배를 초과했다. 새 원장은 마감 봉 시가에 수량을 정하고 종가에서 결제 가능한 현금과 목표 증거금을 검사한다. 자금이 부족하거나 주문 사이에 청산되면 두 레그 주문을 함께 취소한다. |
| 계좌 간 이체 | 주식 매각대금과 배당금은 만기에 증권사 잔고로 들어가며, 거래소 이체에 Fedwire 가용성을 적용한다. 뉴욕 증시 개장일 중 10월 12일과 11월 11일은 결제 휴무로 처리한다. [DTCC 결제 공지](https://files.dtcc.com/download/assets/23036-25/9fd437c6cea411f0b57c0aec4933d5f6) |
| 공유 풀 예산 | 구버전 대표 일별 풀은 115개 배분 구간 중 52개에서 가용 NAV보다 많이 배정했고 최대 초과는 0.22%였다. 현재는 거래비용·결제 대기·동결 비중을 포함한 예산 제약을 풀고 모든 배분의 합계를 검사한다. BUIDL 대표 일별·주간 풀에서 최대 절대 잔차는 각각 `2.22e−16` NAV였다. |
| 배분 신호와 결제 대기 | 후보 결정에 배분 종가 기준 이전 미국 세션의 보유 신호를 사용한다. 주식 축소분마다 당시 현물 가치와 기존 미결제 매각대금을 반영하고, 거래일과 결제일이 다르면 미결제 잔액을 이월한다. 대표 일별 풀의 평균 교차 배분 결제 대기는 5.55%였다. |
| 검정 단위 | 담보별 공유·분리 4개 경로의 차이를 같은 날짜 블록으로 직접 검정했다. 담보 간 시간별 활성 플래그 차이 0건은 보유 여부에 대한 점검이다. |

공유 풀 예산·결제 대기·시차·네 경로 검정의 회귀 사례를 실행했다. `equity_carry_and_shared_pool` 재실행 결과와 표본별 해석은 현재 결과표에서 확인할 수 있다. [공유 풀 테스트](../tests/test_shared_pool_conservation.py) · [주식 원장 테스트](../tests/test_equity_carry.py) · [최신 Window 3 결과](empirical_results_v1.md#3-미국주식-캐리와-크립토주식-공유-풀)

## 5. 보고 가능 범위
### 보고 가능 (Verified & Safe to Claim)
- **Window 1–2 크립토 청산 감축 및 `VolOnly(10x)` 한계**: 5종목 공통 `2,222`일 기본 지연 체결 모형(`h=0%`)에서 `VolCap4_k6_LongPre`는 `Fixed_4x` 대비 청산을 `Ideal 42→10건`, `Fedwire RebalOnly 55→12건`, `Both 49→12건`으로 줄였다. 상한 없는 `VolOnly(10x)`는 `2024.03` 이후 저변동성 구간에서 과잉 레버리지를 유발(`Post_ExNov24` 유일 청산 `2건`)하므로 `4x` 상한 결합이 필요하다.
- **Window 1–2 두-계정 버퍼 프론티어(`Fedwire_Both · VolCap4_k5`)**: `Buf_0pct_TwoBucket` 대비 소액 상시 버퍼 `Static_2pct`가 Full 구간에서 청산 `25→21건`(`p=0.043`), `SR 3.49→4.75`(`p=0.003`), `ES95 0.097%→0.046%`(`p=0.001`)로 개선됐다. 동일 `10%` 명목 기준에서는 `DynBuf_10pct`가 `Static_10pct` 대비 `Post` 연복리(`+0.87%p`)·샤프(`+1.64`)를 유의하게 개선했으나, 전체 구간에서는 청산 최소(`DynBuf_10pct 14건`)와 위험조정 효율(`Static_2pct SR 4.75`) 간 상충관계가 존재한다.
- **Window 1–2 현물 매각 시점 민감도**: `XRP` 동일 5건 청산에서 `next_bar_open`과 `barrier_synced`는 MDD(`-28.45%` vs `-1.48%`)를 크게 바꾸며, 동시 매도 가정의 Full EW5에서는 세 레일 모두 `Fixed_4x → k5 → k6 → k6_LongPre` 순으로 초과 샤프 점추정치가 상승한다.
- **Window 3 주식 캐리.** 11종·115개 수익구간에서 BUIDL VolCap4·2% 설정은 연환산 5.80%, 초과 샤프 1.79, 청산 3건이었다. 0% 버퍼에서도 청산 3건을 기록했다.
- **Window 3 교차 배분.** 동일 Fedwire 제약에서 일별 공유의 50:50 분리 대비 CAGR 차이는 BUIDL +0.04%p, USDT +1.93%p였다. 네 경로 교호작용은 −1.89%p(짝지은 5일 블록 95% 구간 [−2.07, −1.69]%p)였다. 시장·시점·운용 규모를 바꾼 재현은 후속 검증 대상이다.

### 주장 금지 (Unsupported / Out of Scope)
- "`CME` 상장 또는 `EWMA` 전환이 3C 캐리 수익률 하락을 인과적으로 일으켰다" 또는 "단일주 7종 전부가 CME 처리군이다"(`COIN·MSTR`는 CME 최초 상장 외곽이며 `7/16` USDT/USD 변경·거시 펀딩 압축과 혼재).
- "`DynBuf`가 정적 버퍼 전반(`Static_2pct` 포함)을 압도한다", "`BufferRescues`건의 강제청산을 막았다", "`VolCap`이나 `BUIDL`이 청산을 무조건 방지한다".
- "동일 주문·위험예산에서 담보 공유 자체의 알파를 입증했다", "실제 `$10M`을 매일 정확히 `2%` 현금으로 유지하며 기관 호가·시장충격까지 검증했다"(정규화 NAV 기반 배분 모형이며 크립토 활성 1.7% 단일 국면).
- "`VolCap4`가 세 레일 모두에서 반복 가능한 외표본 타이밍 알파를 입증했다"(`Post` 우위는 `2024.11` 급등 방어에 집중), "Fedwire 결제 지연이 투자 성과를 개선한다", "자동 OCO로 `XRP MDD -1.48%`를 보장할 수 있다".

## 6. 두 시장 캐리의 쏠림·VolOnly 결합 검정

- **주문과 자금.** 주식 주문 수량을 마감 한 시간 전의 정보로 확정했다. 종가 체결 시 자금 제약을 검사하고, 결제 대기 중인 매각대금과 거래소 현금을 별도로 관리했다. 기본 실험에서 2%는 거래소 현금 목표이며 체결 후 항상 남겨야 하는 최소 준비금은 0%로 두었다. T+1 만기는 평가 종료일과 독립적으로 계산하며, 결제일 15시(뉴욕) 가용을 가정했다. 시가 이후 펀딩 사건은 시각순으로 정산한다. 시간봉 안에서 고가와 개별 사건의 선후관계는 완전히 관측되지 않는다.
- **통계와 마크.** 양 시장을 같은 종가 간 구간으로 묶었다. 동시 마크 역행손실은 직전 숏 명목과 관측 시간봉 종가로 계산하며 필요한 마크가 결측이면 해당 손실을 결측 처리한다. 본표본 기준 통합 짝비교에서 필요한 마크가 누락된 구간은 0개였다. 따라서 시간봉보다 짧은 가격 움직임이나 호가의 신선도까지 확인한 것으로 해석할 수 없다.
- **재현.** 통합 실행을 서로 다른 출력 폴더에서 두 번 수행했다. 본표본 파일 7개와 11월 파일 4개(각각 매니페스트 포함)의 SHA-256이 모두 일치했다. 전체 테스트 47개가 통과했다. 짝비교의 실현 노출 차이, 3·5·10세션 블록의 민감도, 청산·기대손실 및 시간가중 실제 현금 비중은 실행 결과에 포함한다. [통합 결과](executive_summary.md) · [기준 파일 해시](../results/benchmarks/manifest.json)


## 5. 조달시간 연동 버퍼 검산

실행 전 커밋 `4d09807`에서 480시간·24시간·모형상 5% 및 비교군을 고정했다. 크립토 5종 모두 6월 29일 하루의 마크 OHLC가 기존 패널에서 비어 있었다. 새 실험의 모든 비교군은 Binance Vision의 각 종목 공식 일별 1시간 압축 파일에서 결측 봉만 복구했다(24봉 × 5종). 종목별 원본 URL·SHA-256과 복구 시각은 새 실험 산출물에 기록했다. 두 시장 모두 평가 구간에 필요한 변동성 이력이 확보되었다. 기존 고정 버퍼 명령도 별도로 실행해 이전 원장의 자산별·일별·사건별·최대 부족·통합 집계 5개 CSV가 바이트 단위로 일치함을 확인했다.

고정 2%에 T+1 매각대금 제약을 주문 수량 결정 때 더 엄격히 반영한 행은 주문 거절 차이를 확인한 뒤 추가한 사후 대조군이다. 원장의 충당 부족은 목표 배율에 대한 부족액이며, 가격 예산 초과율은 고정된 별도 보유 수량으로 평가했다. 회귀 검증에는 선행 가격만 사용, 휴장·첫 보충 시각의 경계, 가용자금 보존, T+1, 결측 시 증액 제한, 청산·체결 순서가 포함된다. [결과 및 검증 범위](archive_equity_15asset_summary.md#두-시장에-적용할-버퍼) · [산출물 검증 해시](../results/benchmarks/manifest.json)

## 공통 자본 주문 원장 검산

크립토·미국주식·ETF 15종의 원장을 2026년 5월 16일부터 11월 20일까지 4,533개 시간봉으로 재생했다. BUIDL·VolOnly의 체결 수량 변화와 현물·선물 가격 변화, 펀딩, 배당, 수수료, 대기이자를 이용해 매시간 손익을 독립적으로 복원했다. 시간별 NAV 변화 오차의 최댓값은 초기자본 1 기준 5.24×10⁻¹⁶ 미만이었다. 마지막 종가 후 보유수량은 15종 모두 0이었으며 주식 매각대금은 미결제 잔고에 남았다.

공통 자금 회귀 테스트 10개는 종목 입력 순서에 따른 편향, 사전 제출 수량, 동시 주문의 자금 부족, T+1 결제, 송금 중단 중 증거금 보충, 펀딩 시각과 강제청산 후 현물 매각을 다룬다. 전체 테스트 74개가 통과했다. [회귀 테스트](../tests/test_common_capital.py) · [연속 표본 재현](../src/finda_perp/experiments/common_capital_carry.py)

## 공통 자본 원장의 금리·버퍼·체결비용 검수

BUIDL 이더리움 기관 클래스의 전일 APY 187개(5월 17일~11월 19일)를 공개 관측값과 대조했다. 공급자가 일별 금리를 복리로 연환산하므로 공통 원장의 시간당 환산식과 전액 보유 기준선을 함께 수정했다. 하루 복리로 원래의 일수익률이 복원되는지 회귀 테스트를 추가했다. 동일 원장의 버퍼 0%·2%·5%, 두 잔고 이자 귀속, 양쪽 체결금액과 시간봉 표시 평가의 한계를 검수했다. 원자료는 로컬 입력이며 저장소에는 재현 코드, 숫자표와 결과 파일 해시를 제공한다. [검수 결과](archive_equity_15asset_summary.md#공통-원장의-버퍼와-실행비용-검수) · [검증 해시](../results/benchmarks/manifest.json)

---

## 7. 공통 자본 원장 4차 감사 및 온레저 OES·통계 정합성 수정 (`2026-12-08`)

대상 모듈: `strategies/common_capital.py`, `experiments/common_capital_carry.py`, `experiments/common_capital_buffer_audit.py`, `experiments/common_capital_execution_audit.py`, `tests/test_common_capital.py`

| 등급 | 식별 항목 | 진단 내용 | 적용된 수정 및 검증 |
|---|---|---|---|
| **P0** | **동시 주문 부분 체결의 과다 거절 및 순서 독립성** | 기존 `execute()`가 전체 배치 결제 불가 시 사전 배정 예산만으로 1회 필터링해, 감액·청산으로 풀리는 자금을 반영하지 못해 불필요한 거절(VolOnly 110건)이 발생했음. | 전체 결제 가능 여부를 검사하며 초과 비율 최댓값 주문을 반복 제거하는 **종목 순서 독립적 반복 water-filling**으로 교체(동순위 주문은 대칭성 유지를 위해 동시 탈락). VolOnly 거절 주문 `110 → 45건` 감소. 회귀 테스트 `test_partial_batch_reallocates_freed_budget_when_peer_drops` 추가. |
| **P0** | **거절 후 잔존 숏 보충 누락·중복 집계 및 미충당 지표 분리** | 주문 거절 뒤 잔존 숏의 `top_up()` 누락 또는 같은 봉 예정 보충과의 중복 합산 가능성이 있었고, 예정 보충 미충당과 리밸런싱 사이 봉말 시가평가 드리프트가 분리되지 않았음. | 거절된 잔존 숏에 즉시 `top_up()`을 실행하되 같은 봉 예정 보충 마스크에서 `~rej_crypto`로 중복 집계를 차단하고, `end_underfunded_target_margin` 컬럼을 별도 기록(2% 버퍼 예정 보충 미충당 26시간·최대 1.267% vs 봉말 시가평가 부족 3,694시간·최대 7.336%). 회귀 테스트 `test_rejected_resize_records_underfunded_target_margin_and_attempts_top_up` 추가. |
| **P0** | **온레저 OES 담보 제약(헤어컷·수탁비·주식 적격성) 직접 모형화** | 사후 가산 분해만으로는 BUIDL 담보의 `2%` 헤어컷 잠금, 연 `25bp` 수탁비(0%-APY 시간 포함), 주식 미적격 시 현금 증거금 전환의 자금 제약과 재투자 경로를 검증할 수 없었음. | `common_capital.py`에 종목별 `haircut` 벡터(`margin_yield_equities=False` 시 주식 헤어컷 0%·이자 0%), 선형 차감 `custody_fee_hourly`(0%-APY 시간 포함), `margin_yield_on`을 원장 내부에 구현. 3전략·10개 시나리오(`oes_sensitivity.csv`) 및 동일 25bp 수탁비 차감 패시브 기준선(`1.6114%`) 산출, NAV 보존 오차 `< 10⁻¹⁵` 검증. 회귀 테스트 `test_oes_haircut_and_custody_fee_conserve_nav_and_lock_collateral` 추가. |
| **P0** | **엄격 인과성(`decision_ts < fill_ts`), 지연 주문 쿨다운, 종료 청산 음수 현금 방지** | 크립토 기본 경로의 `decision_ts == fill_ts` 위반 가능성, `crypto_fill_lag_bars=1` 대기 주문의 청산 후 쿨다운 우회 가능성, `terminal=True`·`wire=False` 시 음수 현금 발생 가능성을 점검함. | 크립토 결정 시각을 Binance 1시간봉 실제 마감(`end − 1ms`)으로 기록해 전 주문 `decision_ts < fill_ts` 검증, 대기 큐 체결 전 `next_entry` 쿨다운 차단 추가, `terminal=True` 잔여 수수료를 `cash → token → broker → unsettled` 순으로 정산해 음수 현금 방지 및 종료 재고 0 단언 추가. 회귀 테스트 `test_crypto_fill_lag_and_strict_causality_and_cooldown_guard`, `test_terminal_close_out_with_closed_wire_preserves_nonnegative_cash_and_nav` 추가. |
| **P1** | **3전략 동등 표기, 두 잔고 직접 대응 부트스트랩, APY 환산 범위 일치** | 대표 표가 VolOnly만 강조했고 대응 부트스트랩이 대기이자 경로에만 적용돼 있었으며, 아카이브 분리 계좌 모듈의 APY 환산 기준 표기를 명확히 구분할 필요가 있었음. | 대표 표에 전액 BUIDL·고정 4배·VolOnly·쏠림 조절 4개 행을 동등 병기하고 두 잔고 이자 경로에서 직접 5세션 대응 원형 블록 부트스트랩(`paired_bootstrap_both_yield.csv`, 10,000회) 산출. 공통 원장(`common_capital*.py`)은 유효복리 역산(`expm1(log1p(APY)/8760)`, 패시브 `1.7408%`)을 사용하고, 기존 분리 계좌 아카이브 모듈(`joint_carry_overlay.py`, `carry_buffer_attribution.py`)은 아카이브 표 재현성 보존을 위해 `APY/8760`을 유지함을 명시. 전체 회귀 테스트 **81개** 통과. [회귀 테스트](../tests/test_common_capital.py) · [결과 파일 해시](../results/benchmarks/manifest.json) |

## 8. 담보 회계분해 명세 및 관측 호가·운용 규모(Capacity) 검수 (`2026-12-08`)

- **담보 회계분해·격리마진 경계 명세 ([collateral_accounting_and_margin_bounds.md](collateral_accounting_and_margin_bounds.md))**: 새로운 균형 이론을 과장하지 않고, **정확히 3개의 표시 수식**—(1) 담보수익 원천 역전 조건($u > A/(1+k)$), (2) OES 채택 손익분기 차분식(원천 역전 대비 특수경우 필요충분조건 $r > 2c$ 및 패시브 대비 수탁비 비대칭 명시), (3) 결제 지연 $\tau$ 중 단일 계정 격리마진 생존 경계($1/L > a + m(1+a)$)—로 한정해 실측 장부와 1:1 연결했다. `2026-11-29` 과거 BTC 추세전략의 Miller–Orr `±2%p` 밴드와의 혼합 및 포트폴리오 최적 버퍼 $b^*$ 과잉 도출을 명시적으로 배제했다.
- **관측 호가·거래량 기반 운용 규모 검수 ([common_capital_capacity_audit.py](../src/finda_perp/experiments/common_capital_capacity_audit.py))**: 각 전략의 `execution_audit.csv` 양레그 분모(`VolOnly 26.365배`, `Fixed4 26.559배`, 오차 `< 10⁻¹¹` 단언) 위에서 전 체결 봉 정확 매칭(`VolOnly 1,077건` · `Fixed4 1,075건`, 결측 0건, 누락 시 즉시 예외 발생)과 비교차·정렬 L2 오더북 검증, 범위 밖 손익분기 `NaN` 처리를 적용했다. 현물 추가비용 `0bp` 기준 `VolOnly` 손익분기 AUM 추정치는 표본 실측 1시간 모형 `$2.81M`($Y=0.7$)~`$5.51M`($Y=0.5$), 야간 L2 단일 스위프 `$6.19M`(현물 `+1bp` 시 `$5.10M`), 최근 11~12월 주식 거래대금 보정 사후 민감도 `$4.28M ~ $8.40M`이며, `$10M` 기준 모형별 전체 추가 체결비용 중 `COIN` 비중이 `30.1%~35.1%`를 차지했다. 단위 테스트 4건을 추가해 전체 **85개** 통과, 산출물 3개 CSV와 입력 스냅샷 2건의 SHA-256을 [manifest.json](../results/benchmarks/manifest.json)에 기록했다.

---

## 9. 2026-12-08 기관 용량 확장 2×2 설계 감사 및 순수 전향 OOS 사전 동결

- **공통 원장 확장 및 OES 보충 회계 수정 ([common_capital.py](../src/finda_perp/strategies/common_capital.py))**:
  - 기존 균등 스칼라 `cap`과 완전 하위 호환되는 종목·시점별 `capital_cap` 패널 컬럼과 종목 순서 불변 대칭 워터필링을 `_Treasury.plan()`에 구현했다.
  - 기존 포지션의 미세 리밸런싱만 생략하는 `rebalance_deadband` 파라미터를 추가했다. 신규 진입·청산 종료는 생략하지 않으며, 크립토 지연 큐(`crypto_queue`)에 생략 플래그를 명시적으로 보존하고 무부족 생략 시 `next_resize`를 24시간 갱신하며 `t < next_resize`인 대기 리사이즈 주문을 차단해 `lag=0/1` 모두에서 `DB0`와 동일한 주기를 유지했다. Fedwire 휴장과 미국 종가가 겹치는 날에도 자유 현금 마진 보충이 종가 봉에서 즉시 작동하도록 보완했다.
  - `top_up()`에서 자유 현금을 우선 소진한 뒤 Fedwire 개장 시 토큰(`BUIDL`)에서 보충하는 경우 OES 헤어컷(`haircut_lock`)과 `posted_principal`을 정확히 반영하도록 수정했다(`DB0` 기존 수익 변화 `< 0.001bp`, `Uniform15_DB20` OES 수익 `2.8273%`, NAV 회계 보존 `atol=1e-10`).
- **인과 유동성 상한 및 2×2 분해 ([common_capital_liquidity_cap.py](../src/finda_perp/experiments/common_capital_liquidity_cap.py))**:
  - 주식은 `build_nyse_trading_dates_2026`·`us_market_close_utc` 정규 거래일 격자에 재색인해 공휴일과 조기폐장(`2026-11-27`, `2026-12-24`)을 반영한 직전 20개 정규 거래일 종가 1시간봉 `quote_volume` 중앙값(최소 5세션), 크립토는 실제 주문 결정 시각(`k - 1ms`) 기준으로 조회한 직전 480시간 중앙값(최소 24시간, `available_at = bar_open + 1h < decision_ts`)을 사용해 1ms 경계 누수와 이중 시프트를 차단했고, 결측으로 창 내 관측이 부족하면 만료 상한을 재사용하지 않고 즉시 예외를 발생시키도록 했다.
  - **주요 검증 결과 및 주장 제한**: 5개 설계 모두 무이자·온레저 OES(2%·25bp) 양쪽에서 청산 0건을 기록했다. `Uniform15_DB20`(회전 `−37%`, BUIDL `2.8476%`, OES `2.8273%`, 전액 대비 `+110.68bp` `[+0.281, +1.967]%p`, L2 고정경로 용량 `$9.93M`, 90분위·최대 1h 참여율 `28.5%` / `105.3%`)과 `LiqCap15_DB20`(BUIDL `2.4818%`, OES `2.4379%`, 전액 대비 초과수익 `+74.10bp`의 95% CI `[−0.017, +1.497]%p`, 기준선 대비 `−27.44bp` `[−0.738, +0.107]%p`, 표본 1h $Y=0.7$ 고정경로 용량 `$7.07M`, 최근 11~12월 `$9.84M`, 90분위·최대 1h 참여율 `12.9%` / `38.6%`, 전체 투입률 `73.2%`, 대기 이자 `42.10bp` > 증거금 이자 `25.97bp`)는 사후 확장이다. 이미 관측된 `2026-11-21~12-08`을 워밍업·연결 구간으로 분리하고, 동결 이후 신규 구간인 **`2026-12-09~12-31`**에서 2×2 전체 4개 셀과 파라미터·무포지션 시작(`2026-12-08` 종가 직후 첫 봉 출발)·종료 조건·별도 `oos_*` 출력 경로·1h 참여율 분포 지표를 [manifest.json](../results/benchmarks/manifest.json)에 동결했다. 단위 테스트(워터필링 재배분, OES `top_up` 헤어컷·원금·크립토 `lag=0/1` 주기·Fedwire 휴장 종가 보충, 크립토 `k-1ms` 단조감소 경계, 결측 만료 차단, Memorial Day 공휴일 제외, `11/27` 조기폐장, 전향 OOS 4셀 무포지션 종단 실행) 4건을 강화·추가해 전체 **89개** 통과, `l2_depth_snapshot.json` 64자리 SHA-256 수정 및 공통 원장 전체 CSV 해시를 [manifest.json](../results/benchmarks/manifest.json)에 동기화했다.

---

## 10. 2026-12-08 `$10M` 확장 가설 기각(`NoTrim · Cap25`) 및 대칭 청산 밴드(`Exit_SymBand`) 감사

- **기각된 탐색 가설 기록 (`NoTrim` × `Cap25` 4셀 검증, 엔진 원복)**:
  - `LiqCap15_DB20`(Cell A) 위에서 T+1 강제매도 금지(`NoTrim`)와 상한 `25%` 완화(`Cap25`)를 사전 고정 4셀로 탐색 시험한 결과, 당시 모형상 `$10M` `Hist 1h Y=0.7` 순초과수익이 Cell A `−13.26bp` 대비 `B(NoTrim 15%) −19.00bp`, `C(EqualWt 25%) −22.71bp`, `D(NoTrim 25%) −19.35bp`(`D − A = −6.09bp`)로 모두 악화되어 즉시 기각하고 `common_capital.py`를 `9636d65` 상태로 원복했다.
- **채택 및 전향 동결 (`Exit_SymBand`, [common_capital_exit_hysteresis.py](../src/finda_perp/experiments/common_capital_exit_hysteresis.py))**:
  - `common_capital.py`(`9636d65`)를 변경하지 않고 입력 패널의 인과 `exit` 조건만 사전 고정 3사양(`Exit_0`, `Exit_SymBand`, `Exit_Hold`)으로 비교했다. `Exit_0`가 `2.4818% / 16.14배 / −13.26bp`를 정확히 재현하고, 종목·이벤트별 펀딩 리플레이가 원장 순펀딩과 `10⁻⁶` 이내 일치하며, 중간 NYSE 종가 시각의 크립토 시가 체결 비용은 `side="right"`로 다음 구간에 귀속됨을 확인했다.
  - 추가 파라미터 0개인 `Exit_SymBand`(주식 `ann_fr_7d_lag <= −3%/yr`, 크립토 `rho <= −c_in`)는 탐색 표본 주지표(`$10M · Hist 1h Y=0.7 · Spot 0bp`)에서 **`+37.54bp`**(`Exit_0` 대비 **`+50.80bp`**, 동일 날짜 5세션 대응 블록 95% CI **`[+0.135, +0.951]%p`**; 패시브 BUIDL 대비 95% CI `[−0.441, +1.150]%p`)를 기록했고, 평가한 6개 비용 모형 전부에서 `$10M` 양수(기존 음수였던 5개 모형 모두 흑자 전환; $W^*$ `$31.68M~$76.52M`, L2 `+49.15bp`, OES `2.4976%`, 강제청산 0건, 종목별 총 음펀딩 지급 `42.5bp`, 90분위 1h 참여율 `4.8%`, 최대 `38.6%`)를 기록했다.
  - 탐색 표본 한계를 명시하고 `Exit_0 · Exit_SymBand · Exit_Hold` 3사양을 [manifest.json](../results/benchmarks/manifest.json)에 별도 동결(`2026-12-09~12-31` 순수 전향 OOS, 시작·종료 NYSE 공식 달력 일치 및 `exit_hysteresis_` 덮어쓰기 차단, `oos_exit_*` 출력)했다. 단위 테스트(크립토 대칭 밴드, 중간 종가 크립토 `side="right"` 비용 귀속, 접두사 충돌 차단, 11월 6세션 예행연습)를 추가해 전체 **90개** 통과, 산출물 2개 CSV 포함 전체 17개 해시를 기록했다.

---

## 11. 2026-12-08 이론 기반 동적 전환 경계(`Theory_CostAmort` · `Theory_Bellman_5d`) 구현 및 감사

- **설계 및 독립 코드·인과성 감사 수정 ([common_capital_theory_switching.py](../src/finda_perp/experiments/common_capital_theory_switching.py))**:
  - **P0 수정 2건**: (1) T+1 결제 일수 계산을 원장과 동일한 DTCC 정규 결제 달력(`next_equity_settlement_time(fill_ts)`)의 뉴욕 현지 날짜 차이로 교체(`금→월 3일`, `10/9→10/13 4일`, `11/10→11/12 2일`, DST 안전). (2) `vol_1h`의 전체 파일 중앙값 대체를 차단하는 전용 원시 봉 로더(`load_raw_causal_equity_perp_bars`)를 도입하고 `merge_asof` 전 `.dropna()`를 제거해 20세션 창 결측 시 만료 중앙값 재사용을 차단했다.
  - **P1·P2 수정**: (1) `fit_pooled_ou_5session`에 `L-BFGS-B` 명시 경계·수렴 검사와 `mu=0` 제약 추정(`kappa0, sigma0`)을 추가하고, `build_causal_ou_estimates`를 `2026-05-16 00:00 UTC` 이후 연속 완료 블록(`[t0, t1 - 1h]`)과 금리 커버리지 범위로 제한했다. (2) `solve_bellman_5session`을 `[-1.0, +1.0]` 격자, 양끝 꼬리 포함 정규 CDF 구간 확률(`scipy.stats.norm.cdf`), 실제 다음 블록 경과시간 `dt_next`, 5세션 일치 상태 `x_5s`, 선형 보간 `G(x_5s)` 평가 및 수렴 실패 예외로 보강했다. (3) 크립토 `exit`를 전체 패널에서 생성 후 슬라이스하고 5세션 대조군 `Exit_SymBand_5d`와 종단 비용 대사(`atol=1e-8`)를 추가했다.
  - **검증 결과**: 공정 비교 구간(`2026-06-15 20:00 UTC` 무포지션 앵커, 첫 결정 `2026-06-16`, 종료 `2026-11-20 21:00 UTC`, 111세션, 패시브 `1.4702%`)에서 `Theory_CostAmort`(`+27.78bp`, `Exit_0_SymCrypto` 대비 `+29.83bp` `[+0.049, +0.530]%p`, $W^*$ `$38.71M`, OES 누적 부족 `1,267bp`)과 `Theory_Bellman_5d`(`+29.58bp`, `+31.63bp` `[+0.066, +0.561]%p`, $W^*$ `$38.37M`, OES 누적 부족 `4,529bp`) 모두 6/6 모형 흑자·청산 0건을 기록했다. 단위 테스트(`test_theory_switching_causality_settlement_and_bellman`: DTCC T+1, Bellman 대칭·단조·비용 확대, 미래 데이터 변조에 대한 비용·OU 엄격 불변)를 추가해 전체 **91개** 통과. (OOS 동결은 팀 회의 후 별도 진행 예정이므로 `manifest.json` 미변경.)
- **2026-12-10 — 크립토 5종 동적 담보 제어 (`Krestenko et al., 2026` + OES + 5% 버퍼) 감사 및 수정**:
  - **P0 데이터 수정**: `2021-04 ~ 2023-10` 14,225건의 `funding_mark` 결측 펀딩이 0으로 누락되던 버그를 동시점 `M_open → F_open`으로 보완(누락 `0건`), 744종목·시간 마크 결측의 과거값 복사를 동시점 선물 가격(`F_*`)으로 교정했으며 전 정책·전 구간에서 결측 보완 봉 위 청산은 **`0건`**임을 확인.
  - **P1 인과성·회계·비용 수정**: (1) `common_capital.py` `emergency_deleverage` 목표 수량을 전봉 종가에 사전 확정하고 체결 봉 시가 기반 수량 재작성·미충당 손실 증발·수탁비 차감 후 `posted_principal` 과대 계상을 모두 차단; `alpha_lower` 사용 시 `mark_open` 필수 검증 추가; (2) `1x` 하한이 `eps = 0.001` 위험예산을 초과할 때 인과 진입 차단 및 인과 청산 적용, `dtb3` 이중 지연(D+2→D+1) 제거, 180일 변동성을 마크 종가 수익률과 `hour == 0` 인과 샘플링으로 교정; (3) `$10M` 시장충격을 초기 자본 복리 기준(`qty × px × $10M`), 직전 봉 NAV 분모, 동일 봉 합산 차감, `terminal` 주문 포함으로 교정하고 충격 후 순MDD(`mdd_net10_pct`)를 전 행에 추가; (4) `TopUpOnly_NoDelev`, `+1h` 실행 지연, `0bp` 수탁비, 사전 인과 고정배율(`PriorWin_Fixed_Causal`), 5일 Paired Block Bootstrap (5,000회) 검증 추가.
  - **단위 테스트**: `tests/test_crypto_dynamic_collateral.py` 7개 테스트 포함 전체 **99/99 통과**. `results/benchmarks/manifest.json` 미변경.
- **2026-12-10 (학회 제출용 온레저 검증 감사 · `crypto_conference_validation.py`)**:
  - **P0 인과성 및 공식 계층 MMR 수정**: (1) 시가 체결 시장충격에서 동시봉(`qvol`, `vol_1h`) 참조 가능성을 원천 차단하고, 완료된 직전 봉(`qvol_prev`, `vol_1h_prev`)이 누락되면 `ValueError`를 발생시키도록 `common_capital.py`를 강제했으며 `crypto_dynamic_collateral.py` bar-0 결측 대체와 사후 충격 함수도 직전 봉 기준으로 통일; (2) 임의 계층 MMR 대신 `2026-12-10` 바이낸스 공개 USDT-M 브래킷 API에서 `BTC · ETH · SOL · XRP · DOGE` 공식 구간표를 추출해 [binance_mmr_brackets_snapshot.json](../data/manifests/binance_mmr_brackets_snapshot.json)에 고정 저장(`BTCUSDT $2M -> $11,500`, `XRPUSDT (2M, 10M] -> 5.0% / cum $58,735`).
  - **P1 온레저 예산·지연 격리·타임스탬프·실측 교차검증**: (1) `_Treasury.plan()` 예산 계산에 동일한 직전 봉 시장충격 산식을 반영해 불필요한 배치 거절 제거; (2) `emergency_fill_lag_bars=1`에서 `emerg_topup_queue`(지연 0, `t+1` 시가 즉시 보충)와 `emerg_delev_queue`(2레그 감액만 `+1h` 지연)를 분리하고 체결 직전 조건부 재보충(`extra_tu`)을 제거해 재보충 기회를 동일하게 통제; (3) 봉중 `M_high` 청산 타임스탬프를 `end - 1ms`(`HH:59:59.999Z`)로 교정해 청산일과 NAV 손실일 정렬(총 98건 청산 이벤트 전수 일치); (4) `2026-04-04 ~ 2026-10-31`(211일) DeFiLlama 실측 `BUIDL_eth` APY(D+1 지연, 20bp 보수 이중차감 없음) 교차검증에서 프록시와 Full OES 25bp 누적수익 `2.5bp` 차이(`1.459%` vs `1.434%`) 확인; (5) 빈 `loo_df`·`liq_events_df` 스키마 명시 및 `tests/test_crypto_dynamic_collateral.py` 8개 회귀 테스트 포함 전체 **100/100 통과**. `results/benchmarks/manifest.json` 미변경.
- **2026-12-12 (전면 감사 P0 4건 + P1 핵심 보완 반영)**:
  - **P0 4건 수정**: (1) `fedwire_horizon_hours(..., mode="next_rebal_open")` 추가($\tau_t = \min\{u \ge 24 : \text{FedwireOpen}(t+u)=1\}$, 금요일 15:00 UTC → 58h, 월요일 공휴일 → 82h, DST 반영) 및 기존 `closed_only`와 병행 비교(`Fedwire_AlphaL 4.12% · 0건` vs `NextOpen24h_AlphaL 3.41% · 1건`); (2) `build_fed_board_open_dates` + `load_strict_causal_dtb3_hourly`로 Fedwire 달력과 분리된 연준 이사회(K.8) 공식 휴무일(`2026-07-03` 등 토요일 공휴일의 금요일 대체휴무 포함) 기준 다음 영업일 `16:15 America/New_York` 공표시각 반영(`available_at <= decision_ts`, `15:00 UTC` 및 연준 휴무일 룩어헤드 제거); (3) 원시 현물·선물 시가(`S_open`, `F_open`) 결측 봉에서 평가 보완과 분리해 `trade=False`, `t` 봉 마감 주문 계획 시 미래 `tradable[t+1]` 비참조 및 체결 봉 `tradable[t]` 검사 분리 + `missing_price_emerg_deferrals` 집계로 마크가격 체결 차단; (4) `notebooks/04_crypto_dynamic_collateral_krestenko.ipynb` 신규 실행 반환 키(`realistic`, `buidl` 등 8개) 정합성 수정.
  - **P1 핵심 보완**: (1) `release_collateral_to_token_when_wire_closed=True`로 Fedwire 폐장 중 일반 종료 반환 OES 담보의 즉시 현금화 차단; (2) `emergency_taker_fees=(0.0010, 0.0005)` 민감도(`4.12% → 4.09%`, 청산 `0건`) 추가; (3) 최종 온레저 계층 MMR 엔진 `{0, 2, 5, 7.5, 10}%` 버퍼 그리드(`crypto_onledger_buffer_grid.csv`), `PreOES`/`PostOES` 분리 및 `2024-11` 사후 일수익 제외(동일일 패시브 `3.98%`)·`DOGE`·`XRP` 제외(`crypto_onledger_subperiod_and_exclusions.csv`), 완전한 4셀(`USDT`/`대기만`/`증거금만`/`Full OES`) 원금(`margin_accrual_base`) 기준 동일 주문 2×2 담보이자 귀속 + 24/7 무제약 USDT 대조군(`crypto_onledger_collateral_attribution.csv`), 5일+30일 `Paired Block Bootstrap`, `shortfall_hours`·`end_underfunded_hours`·`max_underfunded_pct` 및 경로별 BUIDL 청산 집계 추가; (4) 음수 수탁비 미납 잔여액 `ArithmeticError` 가드 및 독립 시간별 손익 보존식 회귀 테스트 추가; (5) 깨진 앵커 링크 6건(`docs/research_design.md`, `docs/verification_audit_log.md`) 및 문서 오기 교정.
  - **회귀 테스트**: `tests/test_crypto_dynamic_collateral.py` 13개 포함 전체 **105/105 통과**. `results/benchmarks/manifest.json` 미변경.

## 12. 2026-12-12 크립토 5종 신호·정산 순서 재검증

직전 감사의 4.12%·청산 0건은 기존 고정 ±3%p 신호를 사용한 결과다. [현재 결과표](executive_summary.md)는 Zero-Crossing, He 일별 변형, OU 비용 상각을 사용한다. 기존 15종 통합 연구와 전향 검증 명세는 변경하지 않았다.

| 점검 항목 | 확인한 범위 |
|---|---|
| 결정 시각 | 직전 봉 마감과 OU 완료 블록의 이용 가능 시각을 다음 정각 − 1ms로 맞췄다. 미래 가격·거래량·펀딩·금리를 바꿔도 세 신호의 실제 진입을 포함한 비교 시점까지의 주문과 직전 NAV가 유지됐다. He 경계의 등호, 결측과 종료 시 원시 종가 부재를 검사했다. 실제 1ms 체결 가능성은 검증 범위 밖이다. |
| 금리 | [H.15 공표 일정](https://www.federalreserve.gov/releases/h15/)을 적용했다. 2020-12-24, 2021-06-18, 2024-12-24, 2025-01-09, 2025-12-24·26 휴무와 동일 공표시각의 관측일 우선순위를 회귀 테스트에 포함했다. |
| 원시 펀딩 | 30,675건의 시각·금리 대조에서 중복과 불일치 0건, 양수 시차 14,268건(1~47ms)이었다. 시각·금리·가격 불일치 시 중단한다. 이벤트 가격으로 모두 정각에 정산하는 대조군을 추가했다. 요약 지표는 시간봉 선정산과 18쌍 모두 일치했다. |
| 민감도 | 본표본 9쌍과 위기장 동적 정책 6쌍의 청산 건수·소수 둘째 자리 표시 연복리가 유지됐다. 반올림 전 연복리, 낙폭, 체결 수와 증거금 미달 시간에는 차이가 있다. 위기장 고정 4배의 원시 시각 정산은 Zero 30건·28일, OU 27건·25일, He 21건·21일이다. |
| 검정 | 같은 정책에서 OU − Zero를 따로 검정했다. 위기장 연복리 +3.36%p, 청산일 −1일과 OU를 고정한 동적 제어 − 고정 4배의 +3.12%p, −24일을 구분한다. 본표본 OU − Zero 5일 구간 하한은 +0.00054%p여서 신호 비교 CSV는 소수 여섯 자리까지 보존한다. 30일 구간은 0을 포함한다. |
| 비용 | 주 비교는 연 20bp 비용 가정을 반영한 국채토큰 단순 보유다. 장외담보 운용에 가정한 연 수탁비 25bp는 단순 보유에서 차감하지 않았다. 별도 비용 민감도만 동일 요율을 적용한다. |

**재현 기록**

Python 3.12, pandas 2.3.3, NumPy 2.5.5에서 전체 111개 테스트가 통과했다. NumPy 시간 단위 관련 사용 중단 경고가 남아 있다. [노트북 04](../notebooks/04_crypto_dynamic_collateral_krestenko.ipynb)의 코드 셀을 새 계산과 CSV 읽기 두 경로로 실행했다. 원장 계산은 모의실험 입력별로 병렬 실행한 뒤 같은 입력의 결과를 재사용했다. 주요 결과 14개 표(349행), 부록 4개 표(108행)가 일치했다. 기존 17개 CSV의 기존 열과 행을 대조하고, 일별 NAV와 청산일에서 독립 계산한 짝비교 80행을 확인했다. 부록의 고정 유지증거금·사후 시장충격과 본문의 계층 유지증거금·원장 내 시장충격은 구분한다.

## 13. 2026-12-12 펀딩 기여도와 국채토큰 단순 보유 대비 손익분기점

- 원시 밀리초 정산률을 종목별로 합산해 두 표본과 각 연도 구간의 시장 연율 9행을 대조했다. 정산 간격이 일정하지 않은 SOL도 포함했다. 2025년 5종 동일가중 연율은 3.654853%로 소수 둘째 자리에서 3.65%다.
- 주력 동적 제어 3개 신호 × 2개 구간에서 시간별 손익의 연복리 기여도 합계를 최종 순자산 연복리와 대조했다. 보유 숏 기준 손익분기 연율로 누적 펀딩액을 역산한 뒤 원래 펀딩액을 대체해 단순 보유의 최종 잔액과 일치하는지 확인했다. 가상의 차액이 이후 주문·이자·청산에 미치는 영향은 계산에 포함하지 않았다. [계산식과 해석](executive_summary.md#funding-parity)
- 전체 113개 테스트가 통과했다. 노트북 04의 본문 16개 표에서 원장 재계산과 CSV 읽기 결과가 일치했다. 같은 입력의 원장 결과는 재사용했다. 기존 본문 14개 표는 변동이 없었고, 별도 부록 4개는 기존 CSV를 불러왔다. NumPy 시간 단위 관련 사용 중단 경고가 남아 있다.

## 14. 2026-12-12 He 진입 경계와 저수수료 가정

- 저수수료 왕복 4.86bp를 연율화한 값은 0.53217이다. [DTB3 연 4% 예시와 진입선 점검](executive_summary.md#he-entry)에 베이시스 단위와 ρ 단위를 구분했다. 수수료 등급 적용 여부와 최적 진입선은 확인하지 않았다.
- `python -m finda_perp.experiments.crypto_he_sensitivity`로 진입 조건 3개 × 구간 2개 × 정산 방식 2개를 실행했다. 기본 조건에서 종목별 원시 진입 신호와 위험 한도를 적용한 진입 신호가 모두 본문과 일치함을 검사했다. 시간별 계정 합계와 순자산을 절대오차 1e-9 이내에서 대조했다. 기본 정산 순서에서는 기존 계산과 원시 신호 수, 진입 수, 활성 비중, 전략 및 보유 연복리, 청산 건수, 비용, 회전율, 최대낙폭이 6행 모두 일치했다. 두 정산 방식의 기본 조건 4행은 본문 정산 시차 검증표의 He 동적 제어 결과와도 대조했다. 본표본 편도 1bp에서만 표시 연복리가 시간봉 3.94%, 원시 밀리초 3.93%로 달랐다. 추가 진입선에서는 정산 순서와 청산 판정가격의 영향을 분리하지 않았다.
- 진입 경계의 편도비용만 바꿨고 원장의 체결비용 산식과 종료 규칙은 유지했다. 별도 점검표를 본문 16개 표와 분리했다. 전체 테스트 114개가 통과했고 NumPy 시간 단위 관련 사용 중단 경고가 남아 있다.

## 15. 2026-12-12 연구 브랜치의 24시간 순캐리 실험 설계

이 절은 새 전략의 성과를 계산하기 전에 기록한다. 목표는 5종 현물 매수·선물 매도의 진입 시점에 다음 하루의 비용과 포기 이자를 반영하고, 같은 주문에서 담보 이자의 기여를 분리하는 것이다.

- [He 등 표 8](https://arxiv.org/pdf/2212.06888#page=40)의 가격 수렴·펀딩 분해와 [Inan의 펀딩 예측 연구](https://doi.org/10.1016/j.irfa.2026.105464)의 문제의식을 따른다. [Gârleanu·Pedersen](https://www.nber.org/papers/w15205)의 예측 수익과 거래비용을 함께 보는 관점에서 신규 진입과 기존 포지션의 유지 비용을 구별한다. 아래 하루 단위 규칙은 이 연구에서 정한 근사다. 논문의 최적 정책을 복제했다고 주장하지 않는다.
- 15시 UTC 주문 직전 1ms에 마감한다. 입력은 상수, 직전 24시간의 정산 펀딩 현금 합계, 직전 종가의 선물−현물 차이다. 금액은 모두 결정 시점 현물 종가로 나눈다. 미래 24시간의 실현 펀딩 현금과 오늘 15시 시가의 선물−현물 차이에서 내일 15시 시가의 차이를 뺀 값을 각각 예측한다. 두 목표는 동일 수량 한 단위 보유 조건이다. 실제 주문은 거절·비상감액·청산될 수 있으며 원장에서는 매 정산 때 남은 수량에만 펀딩을 적용한다.
- 5종의 사용 가능한 과거 일별 관측치를 합쳐 매일 확장창 최소제곱법으로 추정한다. 같은 날짜에는 같은 계수를 쓴다. 내일 시가가 필요한 목표는 오늘 시가 직전에 아직 확정되지 않는다. 따라서 시점 t에 시작일이 t−2일 이하인 완료 표본만 학습한다. 결정용 원시 종가가 없으면 새 신호를 만들지 않는다. 이전 BTC 8시간 예측의 승자를 선택하거나 종목별로 모형을 조정하지 않는다.
- 거래 한 단위의 비교 기준은 현물 원금과 헤어컷 포함 납입 원금을 국채토큰으로 보유했을 때의 순이자다. 현재 공표 금리를 하루 유지하고, 납입 원금에서 계속 얻는 장외담보 순이자를 빼서 포기 이자를 구한다. 대기자금 수탁비와 현금 버퍼의 포트폴리오 기회비용은 전체 원장 비교에 남긴다. 국채금리를 두 번 빼지 않는다.
- 예상 펀딩과 베이시스 손익 합계에서 포기 이자를 차감한 값을 g로 둔다. 편도비용 c에는 기존 저수수료와 직전 봉의 거래대금·변동성을 사용한 200만 달러 선물 기준 시장충격을 넣는다. 다음 종료비용을 현재와 같다고 가정한다. 신규 진입은 g > 2c, 보유분은 g ≤ 0이면 종료한다. 지금 닫아도 내일 닫아도 종료비용을 한 번 내므로 유지 판단에서 상쇄한다. 매일 다시 판단하며 실제 보유기간은 하루를 넘을 수 있다.
- 원시 진입·종료 신호는 담보 유형에 공통이다. 자본 1,000만 달러, 종목 상한 25%, 현금 목표 5%, 동적 1~4배·현금 보충·비상감액, 무거래 구간 20%, 헤어컷 2%, 연 수탁비 25bp를 유지한다. 원시 밀리초 정산 방식을 쓴다. 주 비교는 장외담보 재운용과 추가 수탁비 없는 국채토큰 단순 보유다. 같은 조건의 OU와 비교하고, 무이자 주문과 원금을 고정해 이자만 추가하는 분해도 공개한다. 저수수료 적용 자격은 미확인이다. 신호를 바꾸지 않고 체결 수수료만 He의 중간 등급으로 높인 경우를 별도 스트레스로 보고한다.
- 이미 열람한 본표본(2024-04-01~2026-10-31)이 주 분석이고 위기장(2021-04-01~2024-03-31)은 보조 분석이다. 구간마다 현금으로 시작하고 마지막에 전량 청산한다. 11월 한 달은 설계 고정 뒤 추가 수집해 별도 누적수익으로 보고한다. 11월 일부는 다른 연구에 사용됐다. 2026-12-10 유지증거금 구간표도 과거에 소급했다. 어느 구간도 실시간 전향 검증으로 간주하지 않는다.
- 주 지표는 본표본 단순 보유 대비 순연복리 차이다. 동일 날짜의 일별 로그수익률을 짝지어 30일 이동 블록 5,000회(seed 42)로 95% 구간을 구한다. 5일은 민감도다. 두 하한 모두 양수이고 중간 수수료에서도 초과수익이 양수일 때만 후속 전향 검증 후보로 삼는다. 최대낙폭·청산·거래비·회전율·진입 수와 다음 하루의 예측 오차를 병기한다. 11월로 계수 선택이나 검정을 하지 않는다. [White의 데이터 재사용 문제](https://doi.org/10.1111/1468-0262.00152)를 고려해 한 사양만 계산하고 사후 최적화하지 않는다. 재표집 구간에는 이전 연구 선택과 모형 재추정에 따른 불확실성이 모두 반영되지는 않는다.
- 24시간은 매매 판단 간격이다. [바이낸스 기본 8시간 정산](https://www.binance.com/en-NG/support/faq/detail/360033525031)과 구분한다. 고정 횟수를 가정하지 않고 실제 정산 시각·가격·부호를 쓴다. 이 표본의 15시 봉에는 정산이 없는지 검사한다. 15시가 정산과 겹치는 새 자료는 경계 처리를 검증하기 전 계산을 중단한다. 직전 시간봉 종가를 1ms 전 관측할 수 있다고 가정하고 다음 시가에 모의 체결한다. 실제 수신 지연과 체결은 관측하지 못했다. 신호용 담보 기준은 장외담보로 고정하며 원장 비용에는 실제 모의 주문액을 사용한다.
