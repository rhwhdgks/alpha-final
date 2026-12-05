# 검증 · 회계 · 방법론 감사 및 수정 기록 (`verification_audit_log.md`)

> 최종 갱신: `2026-12-05` · 대상 모듈: `strategies/carry_sim.py`, `strategies/equity_carry_sim.py`, `experiments/carry_vol_only.py`, `experiments/carry_dynamic_buffer_and_unwind.py`, `experiments/equity_carry_and_shared_pool.py`, `tests/test_carry_sim.py`, `tests/test_equity_carry.py`  
> 최종 검증 상태: 단위 테스트 **34건 전량 통과** · 반영 커밋 기준: Window 3 Round 3A/3B 감사 완료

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

## 3. 3차 감사: Window 3 미국주식·ETF 현선물 캐리 및 동적 공유 풀 검증 (Round 3A → 3B)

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

## 4. 보고 가능 범위 (Claim Guardrails)

### 보고 가능 (Verified & Safe to Claim)
- **Window 1–2 크립토 청산 감축 및 `VolOnly(10x)` 한계**: 5종목 공통 `2,222`일 기본 지연 체결 모형(`h=0%`)에서 `VolCap4_k6_LongPre`는 `Fixed_4x` 대비 청산을 `Ideal 42→10건`, `Fedwire RebalOnly 55→12건`, `Both 49→12건`으로 줄였다. 상한 없는 `VolOnly(10x)`는 `2024.03` 이후 저변동성 구간에서 과잉 레버리지를 유발(`Post_ExNov24` 유일 청산 `2건`)하므로 `4x` 상한 결합이 필요하다.
- **Window 1–2 두-계정 버퍼 프론티어(`Fedwire_Both · VolCap4_k5`)**: `Buf_0pct_TwoBucket` 대비 소액 상시 버퍼 `Static_2pct`가 Full 구간에서 청산 `25→21건`(`p=0.043`), `SR 3.49→4.75`(`p=0.003`), `ES95 0.097%→0.046%`(`p=0.001`)로 개선됐다. 동일 `10%` 명목 기준에서는 `DynBuf_10pct`가 `Static_10pct` 대비 `Post` 연복리(`+0.87%p`)·샤프(`+1.64`)를 유의하게 개선했으나, 전체 구간에서는 청산 최소(`DynBuf_10pct 14건`)와 위험조정 효율(`Static_2pct SR 4.75`) 간 상충관계가 존재한다.
- **Window 1–2 현물 매각 시점 민감도**: `XRP` 동일 5건 청산에서 `next_bar_open`과 `barrier_synced`는 MDD(`-28.45%` vs `-1.48%`)를 크게 바꾸며, 동시 매도 가정의 Full EW5에서는 세 레일 모두 `Fixed_4x → k5 → k6 → k6_LongPre` 순으로 초과 샤프 점추정치가 상승한다.
- **Window 3 미국주식·ETF 캐리 (`2026-05-18 ~ 10-30`, 115 미국 거래일, SEC `T+1` 원장)**: `BUIDL_VolCap4_k5_Buf2`는 3B **`8.32%`**, 3C **`3.16%`**(전체 **`5.23%`**, `SR 1.72`, 청산 `0건`)를 기록했으며, ETF 4종과 단일주 7종 양쪽에서 수익률과 정규 펀딩률(11종 중 10종)이 하락했다. 동일 원장에서 고정 배율(`3x/4x/5x`: `1/5/14건` 청산)과 무버퍼 `VolCap4+Buf0`(`3건` 청산)은 모두 청산이 발생했다.
- **Window 3 유휴이자 vs 동적 풀링 대체성**: 16종 전 시간봉 동일 활성경로(불일치 `0건`) 기준 `BUIDL` 대 무이자 `USDT`의 CAGR 격차는 `Crypto_Only +3.30%p`, `Separate_Silos_50_50 +1.95%p`, `Equity_Only +0.58%p`, `Dynamic_Shared_Pool +0.05%p`로 배치율 증가에 따라 단조 감소했다. `BUIDL` 하에서는 `T+1` 대기(`5.77%`)와 일별 회전율 수수료(`57.0bp`)로 인해 일별 동적 풀이 50:50 사일로 대비 샤프 개선을 보이지 못했고(`0.88 vs 1.26`), 주간 재배분(`4.72%`, `SR 1.13`)이 일별 재배분(`4.68%`, `SR 0.88`)을 상회했다.

### 주장 금지 (Unsupported / Out of Scope)
- "`CME` 상장 또는 `EWMA` 전환이 3C 캐리 수익률 하락을 인과적으로 일으켰다" 또는 "단일주 7종 전부가 CME 처리군이다"(`COIN·MSTR`는 CME 최초 상장 외곽이며 `7/16` USDT/USD 변경·거시 펀딩 압축과 혼재).
- "`DynBuf`가 정적 버퍼 전반(`Static_2pct` 포함)을 압도한다", "`BufferRescues`건의 강제청산을 막았다", "`VolCap`이나 `BUIDL`이 청산을 무조건 방지한다".
- "동일 주문·위험예산에서 담보 공유 자체의 알파를 입증했다", "실제 `$10M`을 매일 정확히 `2%` 현금으로 유지하며 기관 호가·시장충격까지 검증했다"(정규화 NAV 기반 배분 모형이며 크립토 활성 1.7% 단일 국면).
- "`VolCap4`가 세 레일 모두에서 반복 가능한 외표본 타이밍 알파를 입증했다"(`Post` 우위는 `2024.11` 급등 방어에 집중), "Fedwire 결제 지연이 투자 성과를 개선한다", "자동 OCO로 `XRP MDD -1.48%`를 보장할 수 있다".
