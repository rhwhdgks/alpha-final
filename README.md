# 크립토 무기한선물 캐리: 국채토큰(BUIDL/OES) 담보와 동적 담보 제어

**크립토 5종(`BTC · ETH · SOL · XRP · DOGE`) 24/7 현선물 캐리에서, 국채토큰 담보(`BUIDL/OES`) · `5%` 현금 버퍼 · `Krestenko et al. (2026)` 공표 위험예산 기반 동적 레버리지 및 24/7 자가충당 비상감액을 결합하면, 현실적인 `$10M` 시장충격과 바이낸스 계층 유지증거금 하에서도 청산 위험을 억제하면서 안정적인 비용 후 수익을 얻을 수 있는가?**

- **본표본 (실제 BUIDL 출시 이후)**: `2024-04-01 ~ 2026-10-31` (2.59년 · Binance OES 공식 발표 `2025-11-14` 전/후 분리 병기)
- **부록 위기 스트레스 (사전 설계 구간)**: `2021-04-01 ~ 2024-03-31` (3.00년 · 2021 급변동·루나·FTX 극한장)
- **엄격 인과 현실 마찰 반영**: 완료된 직전 봉(`qvol_prev`, `vol_1h_prev`) 온레저 `$10M` 시장충격 · **`2026-12-10` 공개 바이낸스 USDT-M 계층 MMR 시나리오 소급 적용**([binance_mmr_brackets_snapshot.json](data/manifests/binance_mmr_brackets_snapshot.json)) · 연준 H.15 `16:15 ET` 공표시각 기준 `DTB3` 할인율 프록시 · 결측 현물/선물 체결가격 봉 거래 차단 · Fedwire 폐장 중 반환 OES 담보 토큰 유지 · OES 헤어컷 `2%` · 연 수탁비 `25bp`

---

## 핵심 실증 결과 (`2024-04 ~ 2026-10` · 온레저 `$10M` · 계층 MMR · `5%` 버퍼)

| 정책 (패시브 프록시 `3.99%` · 온레저 `$10M` · `2026-12-10` 계층 MMR) | 실현 배율 | USDT 순수익 | **OES 순수익** | 패시브 대비¹ | USDT 대비² | 온레저 MDD | 모형 청산 | 비상감액 | 보충부족 시간 (봉말부족) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 고정 4배 (`Fixed_4x`) | 3.25x | 0.86% | 2.20% | -1.79%p | +1.34%p | -1.78% | 7건 | 0회 | 758h (6,416h) |
| 사전 고정 (`PriorWin_Fixed_Snapshot`³) | 2.29x | 1.97% | 3.85% | -0.14%p | +1.88%p | -0.90% | 2건 | 0회 | 2,503h (7,655h) |
| `Krestenko_Fedwire_NoAlphaL` (폐장대기 · 하단 미개입) | 2.93x | 1.10% | 3.29% | -0.70%p | +2.19%p | -0.98% | 4건 | 0회 | 1,919h (6,945h) |
| `Krestenko_Fedwire_TopUpOnly` (폐장대기 · 현금 보충만) | 2.94x | 1.84% | 3.16% | -0.83%p | +1.33%p | -2.00% | 3건 | 0회 | 1,938h (7,129h) |
| **`Krestenko_Fedwire_AlphaL` (폐장대기 · 주력)** | **2.99x** | **2.40%** | **4.12%** | **+0.13%p** | **+1.73%p** | **-0.24%** | **0건** | **19회** | **2,993h (7,503h)** |
| `Krestenko_Fedwire_AlphaL_EmergTaker` (비상감액 Taker 10/5bp) | 2.99x | 2.36% | 4.09% | +0.10%p | +1.73%p | -0.24% | 0건 | 19회 | 2,993h (7,503h) |
| `Krestenko_Fedwire_AlphaL_EmergLag1h` (2레그 감액만 +1h 지연) | 2.97x | 2.06% | 4.15% | +0.16%p | +2.09%p | -0.22% | 0건 | 16회 | 2,922h (7,552h) |
| **`Krestenko_Fedwire_NextOpen24h_AlphaL`**⁴ (다음 정기 조달시점) | **2.75x** | **1.59%** | **3.41%** | **-0.58%p** | **+1.81%p** | **-2.01%** | **1건** | **12회** | **2,845h (6,837h)** |
| `Krestenko_1d_AlphaL` (24시간 기준모형) | 3.07x | 1.71% | 3.47% | -0.52%p | +1.76%p | -1.93% | 1건 | 19회 | 2,373h (7,256h) |

¹ 패시브 대비 `+0.13%p`는 관측 차이다. ² `USDT 대비`는 별도 재실행한 총성과 차이이며, 동일 주문 고정 2×2 귀속(4개 셀 · 원금 기준)에서는 `USDT 2.40% · 대기만 BUIDL 3.69% · 증거금만 OES 2.82% · Full OES 4.10%` (총 담보이자 `+463.4bp`, 증거금 비중 `24.3%`; 24/7 무제약 USDT 대조군 `2.02% · 1건`). ³ `PriorWin_Fixed_Snapshot`은 사전표본 실현 활성 배율 평균(약 `2.61배`)을 본표본 고정 목표로 전환해 실현 배율 `2.29배`를 기록했다. ⁴ `Fedwire_AlphaL`은 Fedwire 폐장 중 대기시간(`closed_only`)을, `Fedwire_NextOpen24h_AlphaL`은 24시간 리밸런싱 이후 첫 개장까지의 시간($\tau_t = \min\{u \ge 24 : \text{FedwireOpen}(t+u)=1\}$)을 위험기간으로 적용한 병행 비교다.

- **통계 검정 (온레저 5일 & 30일 Paired Block Bootstrap, 5,000회)**:
  - **고정 4배 대비 전체 정책 개선 (`Fedwire_AlphaL − Fixed_4x`)**: 본표본 5일 연 **`+1.93%p`**(`[+0.53, +3.63]`) · 청산일 **`-7.0일`**(`[-13.0, -2.0]`), 30일 **`+1.93%p`**(`[+0.39, +4.12]`) · **`-7.0일`**(`[-16.0, -1.0]`); 스트레스 5일 **`+2.17%p`**(`[+0.07, +4.72]`) · **`-21.0일`**(`[-31.0, -12.0]`), 30일 **`+2.17%p`**(`[+0.10, +3.80]`) · **`-21.0일`**(`[-34.0, -6.0]`).
  - **비상감액 단독 증분 (`AlphaL − TopUpOnly`)**: `Fedwire` 본표본 `+0.96%p`(`[-0.01, +2.41]`) · `-3.0일`(`[-7.0, 0.0]`)로 0을 포함하나 스트레스 청산일 **`-6.0일`**(`[-11.0, -2.0]`) 유의; `NextOpen24h` 본표본에서는 5일 **`+0.42%p`**(`[+0.04, +0.99]`) 유의(청산 `3 → 1건`).
  - **불리한 비교 투명 공개**: 사전 고정(`PriorWin`) 대비 `+0.28%p`(`[-0.10, +0.99]`)는 미유의이며, 스트레스 구간에서 `Fedwire_AlphaL`은 `1d_AlphaL`보다 연 **`-1.76%p`**(`[-2.48, -1.10]`), `NextOpen24h_AlphaL`은 `Fedwire_AlphaL`보다 연 **`-2.70%p`**(`[-4.74, -1.14]`) 낮다.
- **실측 `BUIDL_eth` 211일 중첩 검증 (`2026-04-04 ~ 2026-10-31`)**: DeFiLlama 실측 `BUIDL_eth` APY(D+1 지연)와 프록시의 Full OES 25bp 누적수익 차이는 **`2.5bp`**(`1.450%` vs `1.425%`, 전 경로 청산 `0건`)였다. 해당 침체기 실측 Full OES는 동일 25bp 수탁비 패시브(`1.821%`)보다 `-39.6bp` 낮았으나 무이자 USDT(`0.353%`) 대비 **`+107.2bp`** 하방을 방어했다.
- **종목·시기 편중 및 한계**: 본표본 전체 청산 사건은 모두 Binance OES 공식 발표(`2025-11-14`) 이전에 발생했고, 고정 4배(`Fixed_4x`) 청산 7건 전부가 `DOGE · XRP`에서 발생했다(타 정책에서는 `ETH · BTC` 청산도 일부 발생; `PostOES` 구간은 전 정책 청산 `0건`, OES `2.59%` vs USDT `0.61%`; `DOGE · XRP` 동시 제외 시 `Fixed_4x`도 청산 `0건`). 스트레스 구간에서 2레그 감액만 `+1h` 지연하면 `5.41% · 2건 → 3.01% · 4건`으로 악화되므로 실전 자동화가 필수다. `5%` 버퍼는 사전표본 재검토 이력이 있으며 최종 온레저 그리드에서는 `2%`(`4.22% · 0건`)~`7.5%`(`4.05% · 0건`) 구간을 함께 보고한다([상세 보고서](docs/executive_summary.md)).

---

## 팀원 코드 검토 및 보강 가이드 (핵심 6개 파일)

저장소에는 과거 15종(미국주식+크립토) 탐색 코드도 보존되어 있으나, **최종 크립토 연구 검토·보강 시 아래 6개 파일만 보시면 됩니다.**

| 순서 | 파일 경로 | 역할 | 팀원 검토 · 보강 포인트 |
|---:|---|---|---|
| 1 | [src/finda_perp/strategies/common_capital.py](src/finda_perp/strategies/common_capital.py) | 공통 자본 원장 · 청산 · 2레그 비상감액 엔진 | 온레저 충격(`execute`, `emergency_deleverage`, `unwind`), 계층 MMR(`maintenance_margin`), `release_collateral_to_token_when_wire_closed`, `emergency_taker_fees`, `emerg_topup_queue`/`emerg_delev_queue` 분리 검토 |
| 2 | [src/finda_perp/experiments/crypto_dynamic_collateral.py](src/finda_perp/experiments/crypto_dynamic_collateral.py) | Krestenko 위험예산 · H.15 DTB3 · 결측 체결 차단 | `fedwire_horizon_hours` (`closed_only` vs `next_rebal_open`), `load_strict_causal_dtb3_hourly`, `±3%p` 펀딩 진입·청산 규칙 검토 |
| 3 | [src/finda_perp/experiments/crypto_conference_validation.py](src/finda_perp/experiments/crypto_conference_validation.py) | 최종 온레저 `$10M` · 계층 MMR · 실측 BUIDL · 민감도 8종 | 양쪽 Fedwire 위험기간, 5일·30일 `Paired Block Bootstrap`, 온레저 버퍼 그리드, OES 전후·종목 제외, 동일 주문 2×2 귀속 검토 |
| 4 | [data/manifests/binance_mmr_brackets_snapshot.json](data/manifests/binance_mmr_brackets_snapshot.json) | `2026-12-10` 바이낸스 공식 USDT-M 계층 MMR | 5종목 55개 구간 경계(`cap`, `mmr`, `cum`) 연속성 확인 |
| 5 | [tests/test_crypto_dynamic_collateral.py](tests/test_crypto_dynamic_collateral.py) | 크립토 핵심 인과성·회계·지연 회귀 테스트 (13개) | `next_rebal_open`(58h/82h/DST), 연준 이사회 H.15 휴무(`2026-07-03`)·`16:15 ET` 공표, 미래 `tradable[t+1]` 비참조, 폐장 반환 토큰, 시간별 손익 보존식 등 검증 |
| 6 | [notebooks/04_crypto_dynamic_collateral_krestenko.ipynb](notebooks/04_crypto_dynamic_collateral_krestenko.ipynb) | 발표·시각화용 전체 결과 재현 노트북 | 8개 CSV 즉시 로딩(`RUN_FRESH=False`) 및 신규 실행(`RUN_FRESH=True`) 양쪽 지원 · 발표용 차트 보강 |

---

## 빠른 실행 (3줄)

```bash
# 0. 환경 설치 (최초 1회)
python3 -m venv .venv && source .venv/bin/activate && pip install -e ".[dev]"

# 1. 단위 테스트 (전체 105개 회귀 테스트 — 크립토 핵심 13개 포함)
pytest -q

# 2. 최종 학회 온레저 검증 (8개 CSV 생성: 양쪽 Fedwire · 5d/30d Bootstrap · 버퍼 · 제외 · 2×2 귀속)
python -m finda_perp.experiments.crypto_conference_validation

# 3. 평면 0.5% MMR 사후 충격 기준선 및 Era2/Era3 시기 분해
python -m finda_perp.experiments.crypto_dynamic_collateral
```

노트북 실행: `jupyter lab notebooks/04_crypto_dynamic_collateral_krestenko.ipynb` *(참고: 로컬 원시 시장자료 `data/raw/crypto_arb/` 및 `data/raw/rwa/defillama_rwa_yields_daily.csv` 필요)*

---

## 문서 및 아카이브

- [최종 크립토 연구 요약 · 발표 구성안](docs/executive_summary.md)
- [코드·회계·인과성 감사 기록](docs/verification_audit_log.md)
- [담보 회계분해 및 격리마진 생존 경계](docs/collateral_accounting_and_margin_bounds.md)
- [데이터 계약 및 Zero Look-Ahead 규칙](docs/data_contracts.md)
- *참고 (과거 탐색 아카이브)*: 미국주식·ETF 10종 혼합 및 15종 통합 원장 탐색 기록은 [docs/archive_equity_15asset_summary.md](docs/archive_equity_15asset_summary.md)와 기존 `common_capital_*` / `equity_*` 모듈·노트북(`01~03`)에 보존되어 있다.
