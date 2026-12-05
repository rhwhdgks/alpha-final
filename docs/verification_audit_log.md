# 검증 · 회계 · 방법론 감사 및 수정 기록 (`verification_audit_log.md`)

> 최종 갱신: `2026-12-05` · 대상 모듈: `strategies/carry_sim.py`, `experiments/carry_vol_only.py`, `experiments/carry_dynamic_buffer_and_unwind.py`, `tests/test_carry_sim.py`  
> 최종 검증 상태: 단위 테스트 **27건 전량 통과** · 반영 커밋 기준: `7e667d4`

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

## 3. 보고 가능 범위 (Claim Guardrails)

### 보고 가능 (Verified & Safe to Claim)
- **청산 감축 효과**: 5종목 공통 `2,222`일 기본 지연 체결 모형(`h=0%`)에서 `VolCap4_k6_LongPre`는 `Fixed_4x` 대비 청산을 `Ideal 42→10건`, `Fedwire RebalOnly 55→12건`, `Both 49→12건`으로 줄였다. 다만 수익률·샤프·낙폭 개선 방향은 레일에 따라 다르다.
- **상한 없는 `VolOnly(L_max=10x)`의 한계**: `2024.03` 이후 저변동성 구간에서 과잉 레버리지를 유발해 `2024.11` 급등 구간을 제외한 평시(`Post_ExNov24`)에서도 유일하게 청산 `2건`이 발생하므로 보수적 상한(`4x`) 결합이 필요하다.
- **동일 두-계정 버퍼 프론티어(`Fedwire_Both · VolCap4_k5`)**: `Buf_0pct_TwoBucket` 대비 소액 상시 버퍼 `Static_2pct`가 Full 구간에서 청산 `25→21건`(`p=0.043`), `SR 3.49→4.75`(`p=0.003`), `ES95 0.097%→0.046%`(`p=0.001`)로 개선됐다. 동일 `10%` 명목 기준에서는 `DynBuf_10pct`가 `Static_10pct` 대비 `Post` 연복리(`+0.87%p`)·샤프(`+1.64`)를 유의하게 개선했으나, 전체 구간에서는 청산 최소(`DynBuf_10pct 14건`)와 위험조정 효율(`Static_2pct SR 4.75`) 간 상충관계가 존재한다.
- **현물 매각 시점 민감도**: `XRP` 동일 5건 청산에서 `next_bar_open`(보수적 1시간 지연)과 `barrier_synced`(시간봉 기반 동시 매도 민감도)는 MDD(`-28.45%` vs `-1.48%`)를 크게 바꾸며, 동시 매도 가정의 Full EW5에서는 세 레일 모두 `Fixed_4x → k5 → k6 → k6_LongPre` 순으로 초과 샤프 점추정치가 상승한다.

### 주장 금지 (Unsupported / Out of Scope)
- "`DynBuf`가 정적 버퍼 전반(`Static_2pct` 포함)을 통계적으로 압도한다" 또는 "`BufferRescues`건의 강제청산을 막았다"(부분 보충 포함 카운터임).
- "`VolCap4`가 세 레일 모두에서 반복 가능한 외표본 타이밍 알파를 입증했다"(`Post` 우위는 `2024.11` 급등 방어에 집중되어 있으며 `Post_ExNov24`에서는 무차별).
- "실제 자동 OCO 주문으로 `XRP MDD`를 `-1.48%`까지 보장할 수 있다"(`barrier_synced`는 시간봉 기반 합성 민감도이며, 실제 실현 가능성은 틱·호가 동기화 검증이 필요함).
- "Fedwire 결제 지연이 투자 성과를 개선한다"(특정 주말·연휴 진입 2건 회피로 인한 표본 우연 효과).
