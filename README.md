# 크립토 무기한선물 캐리: 국채토큰(BUIDL/OES) 담보와 동적 담보 제어

> **한눈에 보는 결론 (`2024-04 ~ 2026-10` · 크립토 5종 · 온레저 `$10M` · `5%` 버퍼)**
> - **주력 성과 (`Krestenko_Fedwire_AlphaL`)**: 연 **`4.12%`** · MDD **`-0.24%`** · 모형 청산 **`0건`** (고정 4배 `2.20% · 7건` 대비 연 **`+1.93%p`** · 청산일 **`-7일`** 유의 개선).
> - **역할 분담**: `5%` 현금 버퍼 + 24/7 2레그 비상감액이 **생존(청산·낙폭 억제)**을 지키고, `BUIDL/OES` 국채토큰 담보가 **보수적 운용의 기회비용**을 보전(`USDT 2.40% → OES 4.12%`).
> - **검증 범위**: 연준 K.8 공표시각(`16:15 ET`), `2026-12-10` 바이낸스 공식 계층 MMR, 결측 체결 차단, 폐장 반환 담보 토큰 유지, 비상 Taker 수수료(`10/5bp`), 실측 `BUIDL_eth` 211일 중첩(`2.5bp` 일치) 반영 · 단위 테스트 **`105/105` 통과**.

---

## 1. 실험 설정

- **대상 자산**: 크립토 5종(`BTC · ETH · SOL · XRP · DOGE`) 24/7 현물 롱 + 동일 수량 무기한선물 숏 공통 자본 원장
- **표본 분리**: 본표본 `2024-04-01 ~ 2026-10-31` (2.59년 · Binance OES 공식 발표 `2025-11-14` 전/후 분리) / 부록 극한장 `2021-04-01 ~ 2024-03-31` (3.00년)
- **담보 · 비용**: OES 헤어컷 `2%` · 연 수탁비 `25bp` · 직전 봉(`qvol_prev`, `vol_1h_prev`) 온레저 `$10M` 시장충격 · `2026-12-10` 바이낸스 계층 MMR 소급 시나리오([binance_mmr_brackets_snapshot.json](data/manifests/binance_mmr_brackets_snapshot.json))
- **인과성 통제**: 연준 이사회(K.8) 영업일 `16:15 ET` 공표 기준 `DTB3` 할인율 프록시 · 결측 현물/선물 체결가격 차단 · 미래 `tradable[t+1]` 비참조 · Fedwire 폐장 중 반환 OES 담보 토큰 유지

---

## 2. 본표본 핵심 결과 (`2024-04 ~ 2026-10` · 패시브 프록시 `3.99%`)

| 정책 (`5%` 버퍼 · 온레저 `$10M` · 계층 MMR) | **OES 순수익** | USDT 순수익 | 온레저 MDD | 모형 청산 | 비상감액 |
|---|---:|---:|---:|---:|---:|
| 고정 4배 (`Fixed_4x`) | 2.20% | 0.86% | -1.78% | 7건 | 0회 |
| 사전 고정 (`PriorWin_Fixed_Snapshot`¹) | 3.85% | 1.97% | -0.90% | 2건 | 0회 |
| `Krestenko_Fedwire_TopUpOnly` (현금 보충만) | 3.16% | 1.84% | -2.00% | 3건 | 0회 |
| **`Krestenko_Fedwire_AlphaL` (폐장대기 · 주력)** | **4.12%** | **2.40%** | **-0.24%** | **0건** | **19회** |
| `Krestenko_Fedwire_AlphaL_EmergTaker` (비상 Taker 10/5bp) | 4.09% | 2.36% | -0.24% | 0건 | 19회 |
| `Krestenko_Fedwire_NextOpen24h_AlphaL`² (다음 정기 조달시점) | 3.41% | 1.59% | -2.01% | 1건 | 12회 |

¹ 사전표본 실현 활성 배율 평균(약 `2.61배`)을 고정 목표로 전환해 본표본에서 실현 `2.29배`를 기록.
² `Fedwire_AlphaL`은 Fedwire 폐장 중 대기시간(`closed_only`), `NextOpen24h_AlphaL`은 24시간 리밸런싱 후 첫 개장까지의 시간($\tau_t = \min\{u \ge 24 : \text{FedwireOpen}(t+u)=1\}$)을 위험기간으로 사용한 병행 비교.

<details>
<summary><b>전체 9개 정책 상세표 (실현 배율 · 패시브 대비 · 보충부족/봉말부족 시간 포함)</b></summary>

| 정책 (`5%` 버퍼 · 패시브 `3.99%`) | 실현 배율 | USDT | OES | 패시브 대비 | USDT 대비 | MDD | 청산 | 비상감액 | 보충부족 (봉말부족) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Fixed_4x` | 3.25x | 0.86% | 2.20% | -1.79%p | +1.34%p | -1.78% | 7건 | 0회 | 758h (6,416h) |
| `PriorWin_Fixed_Snapshot` | 2.29x | 1.97% | 3.85% | -0.14%p | +1.88%p | -0.90% | 2건 | 0회 | 2,503h (7,655h) |
| `Krestenko_Fedwire_NoAlphaL` | 2.93x | 1.10% | 3.29% | -0.70%p | +2.19%p | -0.98% | 4건 | 0회 | 1,919h (6,945h) |
| `Krestenko_Fedwire_TopUpOnly` | 2.94x | 1.84% | 3.16% | -0.83%p | +1.33%p | -2.00% | 3건 | 0회 | 1,938h (7,129h) |
| **`Krestenko_Fedwire_AlphaL`** | **2.99x** | **2.40%** | **4.12%** | **+0.13%p** | **+1.73%p** | **-0.24%** | **0건** | **19회** | **2,993h (7,503h)** |
| `Krestenko_Fedwire_AlphaL_EmergTaker` | 2.99x | 2.36% | 4.09% | +0.10%p | +1.73%p | -0.24% | 0건 | 19회 | 2,993h (7,503h) |
| `Krestenko_Fedwire_AlphaL_EmergLag1h` | 2.97x | 2.06% | 4.15% | +0.16%p | +2.09%p | -0.22% | 0건 | 16회 | 2,922h (7,552h) |
| `Krestenko_Fedwire_NextOpen24h_AlphaL` | 2.75x | 1.59% | 3.41% | -0.58%p | +1.81%p | -2.01% | 1건 | 12회 | 2,845h (6,837h) |
| `Krestenko_1d_AlphaL` | 3.07x | 1.71% | 3.47% | -0.52%p | +1.76%p | -1.93% | 1건 | 19회 | 2,373h (7,256h) |

</details>

---

## 3. 핵심 검증 요약 및 한계

- **통계 유의성 (5일 · 30일 Paired Block Bootstrap, 5,000회)**
  - **`Fedwire_AlphaL − Fixed_4x`**: 본표본 5일 **`+1.93%p`** `[+0.53, +3.63]` · 30일 `[+0.39, +4.12]`, 청산일 **`-7.0일`** (스트레스 5일·30일 **`+2.17%p`**, **`-21.0일`** — 모두 유의).
  - **비상감액 단독 증분 (`AlphaL − TopUpOnly`)**: `Fedwire` 본표본 `+0.96%p` `[-0.01, +2.41]` · `-3.0일` (0 포함, 스트레스 청산일 **`-6.0일`** 유의) / `NextOpen24h` 본표본 5일 **`+0.42%p`** `[+0.04, +0.99]` 유의.
  - **미유의 · 불리한 비교**: `PriorWin` 대비 `+0.28%p` `[-0.10, +0.99]`(미유의), 패시브 대비 `+0.13%p`(관측 차이), 스트레스에서 `Fedwire_AlphaL`은 `1d_AlphaL` 대비 **`-1.76%p`** `[-2.48, -1.10]`, `NextOpen24h_AlphaL`은 `Fedwire_AlphaL` 대비 **`-2.70%p`** `[-4.74, -1.14]`.
- **실측 `BUIDL_eth` 211일 중첩 & 동일 주문 4셀 2×2 귀속**
  - DeFiLlama 실측 `BUIDL_eth` APY(`2026-04-04 ~ 2026-10-31`, 전 경로 청산 `0건`)와 프록시의 Full OES 25bp 누적수익 차이는 **`2.5bp`**(`1.450%` vs `1.425%`). 침체기 실측 Full OES는 동일 25bp 수탁비 패시브(`1.821%`) 대비 `-39.6bp`이나 무이자 USDT(`0.353%`) 대비 누적 **`+107.2bp`** 방어.
  - 동일 주문·원금(`margin_accrual_base`) 기준 4셀 귀속: `USDT 2.40%` · `대기만 3.69%` · `증거금만 2.82%` · **`Full OES 4.10%`** (총 `+463.4bp`, 증거금 비중 `24.3%`; 24/7 무제약 USDT 대조군 `2.02% · 1건`).
- **시기 · 종목 편중 및 실행 한계**
  - 본표본 청산 사건 전부가 Binance OES 공식 발표(`2025-11-14`) 이전에 발생했고, `Fixed_4x` 청산 7건 전부가 `DOGE · XRP`에 집중됐다(타 정책에서는 `ETH · BTC` 청산 일부 존재; `PostOES` 실운영기는 전 정책 청산 `0건`, OES `2.59%` vs USDT `0.61%` 연 `+1.98%p` 하방 방어; `DOGE · XRP` 동시 제외 시 `Fixed_4x`도 청산 `0건`).
  - 극한장(`2021-04 ~ 2024-03`)에서 2레그 감액만 `+1h` 지연하면 `5.41% · 2건 → 3.01% · 4건`으로 악화돼 실전 자동화 집행이 필수다.
  - `5%` 버퍼는 사전표본 재검토 이력이 있으며, 최종 온레저 계층 MMR 그리드에서는 `2%`(`4.22% · 0건`)~`7.5%`(`4.05% · 0건`) 전 구간을 함께 보고한다([상세 보고서](docs/executive_summary.md)).

---

## 4. 팀원 코드 검토 · 보강 가이드 (핵심 6개 파일)

과거 15종(미국주식+크립토) 코드도 저장소에 보존되어 있으나, **최종 크립토 연구 검토·보강은 아래 6개 파일만 보시면 됩니다.**

| 순서 | 파일 | 역할 | 주요 검토 · 보강 포인트 |
|---:|---|---|---|
| 1 | [common_capital.py](src/finda_perp/strategies/common_capital.py) | 공통 자본 원장 · 청산 · 비상감액 엔진 | 온레저 충격(`execute`, `emergency_deleverage`, `unwind`), 계층 MMR(`maintenance_margin`), 폐장 반환 토큰 유지, 미래 `tradable[t+1]` 비참조, Taker 수수료 |
| 2 | [crypto_dynamic_collateral.py](src/finda_perp/experiments/crypto_dynamic_collateral.py) | Krestenko 위험예산 · H.15 DTB3 · 결측 차단 | `fedwire_horizon_hours`(`closed_only`/`next_rebal_open`), 연준 K.8 달력(`build_fed_board_open_dates`), `±3%p` 펀딩 규칙 |
| 3 | [crypto_conference_validation.py](src/finda_perp/experiments/crypto_conference_validation.py) | 최종 온레저 검증 (8개 CSV 생성) | 양쪽 Fedwire, 5일·30일 Bootstrap, 온레저 버퍼 그리드, OES 전후·종목 제외, 4셀 2×2 귀속 |
| 4 | [binance_mmr_brackets_snapshot.json](data/manifests/binance_mmr_brackets_snapshot.json) | `2026-12-10` 바이낸스 계층 MMR | 5종목 55개 구간 경계(`cap`, `mmr`, `cum`) 연속성 |
| 5 | [test_crypto_dynamic_collateral.py](tests/test_crypto_dynamic_collateral.py) | 크립토 핵심 회귀 테스트 (13개) | `next_rebal_open`(58h/82h/DST), `2026-07-03` K.8 휴무, 미래 `tradable` 비참조, 시간별 손익 보존식 |
| 6 | [04_crypto_dynamic_collateral_krestenko.ipynb](notebooks/04_crypto_dynamic_collateral_krestenko.ipynb) | 최종 결과 재현 · 시각화 노트북 | 8개 CSV 즉시 로딩(`RUN_FRESH=False`) 및 신규 실행(`True`) 지원 · 발표용 차트 보강 |

---

## 5. 빠른 실행

```bash
# 0. 환경 설치 (최초 1회)
python3 -m venv .venv && source .venv/bin/activate && pip install -e ".[dev]"

# 1. 단위 테스트 (전체 105개 — 크립토 핵심 13개 포함)
pytest -q

# 2. 최종 온레저 학회 검증 (8개 CSV 생성)
python -m finda_perp.experiments.crypto_conference_validation

# 3. 평면 0.5% MMR 사후 충격 기준선 및 Era2/Era3 시기 분해
python -m finda_perp.experiments.crypto_dynamic_collateral
```

노트북 실행: `jupyter lab notebooks/04_crypto_dynamic_collateral_krestenko.ipynb` *(로컬 원자료 `data/raw/crypto_arb/` 및 `data/raw/rwa/defillama_rwa_yields_daily.csv` 필요)*

---

## 6. 문서 및 아카이브

- [최종 크립토 연구 요약 · 발표 7슬라이드 구성안](docs/executive_summary.md)
- [코드 · 회계 · 인과성 감사 기록](docs/verification_audit_log.md)
- [담보 회계분해 및 격리마진 생존 경계](docs/collateral_accounting_and_margin_bounds.md)
- [데이터 계약 및 Zero Look-Ahead 규칙](docs/data_contracts.md)
- *과거 탐색 아카이브*: 미국주식 10종 혼합 및 15종 통합 원장 기록은 [docs/archive_equity_15asset_summary.md](docs/archive_equity_15asset_summary.md)와 기존 `common_capital_*` / `equity_*` 모듈·노트북(`01~03`)에 보존되어 있다.
