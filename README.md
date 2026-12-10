# 크립토 무기한선물 캐리: 국채토큰(BUIDL/OES) 담보와 동적 담보 제어

**크립토 5종(`BTC · ETH · SOL · XRP · DOGE`) 24/7 현선물 캐리에서, 국채토큰 담보(`BUIDL/OES`) · `5%` 현금 버퍼 · 동적 레버리지 및 24/7 비상감액(`Krestenko et al., 2026`)을 결합하면 청산 위험을 제어하면서도 안정적인 비용 후 수익을 얻을 수 있는가?**

- **본표본 (실제 BUIDL 출시 이후)**: `2024-04-01 ~ 2026-10-31` (2.59년, 5% 현금 버퍼)
- **부록 위기 스트레스 (사전 설계 구간)**: `2021-04-01 ~ 2024-03-31` (3.00년, 2021 급변동·루나·FTX 극한장)
- **현실 마찰 반영**: 완료된 직전 봉(`qvol_prev`, `vol_1h_prev`)만 쓰는 **엄격 인과 온레저 `$10M` 시장충격** + **`2026-12-10` 바이낸스 공식 USDT-M 계층 MMR 스냅샷**([binance_mmr_brackets_snapshot.json](data/manifests/binance_mmr_brackets_snapshot.json)) + OES 헤어컷 `2%` · 연 수탁비 `25bp` · 공식 Fedwire 휴장 제약

---

## 핵심 실증 결과 (`2024-04 ~ 2026-10` · 온레저 `$10M` · 계층 MMR · `5%` 버퍼)

| 정책 (패시브 국채 프록시 `3.99%`) | 실현 배율 | USDT 순수익 | **OES 순수익** | 패시브 대비¹ | USDT 대비 | 온레저 MDD | 모형 청산 | 비상감액 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 고정 4배 (`Fixed_4x`) | 3.25x | 0.87% | 2.20% | -1.78%p | +1.33%p | -1.78% | 7건 | 0회 |
| 사전 고정 (`PriorWin_Fixed_Snapshot`²) | 2.29x | 1.98% | 3.86% | -0.13%p | +1.88%p | -0.89% | 2건 | 0회 |
| `Krestenko_Fedwire_NoAlphaL` (하단 개입 없음) | 2.93x | 1.11% | 3.30% | -0.68%p | +2.19%p | -0.98% | 4건 | 0회 |
| `Krestenko_Fedwire_TopUpOnly` (현금 보충만) | 2.94x | 1.09% | 3.22% | -0.77%p | +2.13%p | -1.86% | 3건 | 0회 |
| **`Krestenko_Fedwire_AlphaL` (주력)** | **2.99x** | **2.38%** | **4.13%** | **+0.14%p** | **+1.75%p** | **-0.24%** | **0건** | **19회** |
| `Krestenko_Fedwire_AlphaL_EmergLag1h` (2레그 감액만 +1h 지연) | 2.96x | 2.39% | 4.15% | +0.16%p | +1.76%p | -0.22% | 0건 | 17회 |
| `Krestenko_1d_AlphaL` (24시간 기준모형) | 3.07x | 1.72% | 3.47% | -0.51%p | +1.75%p | -1.93% | 1건 | 19회 |

¹ 패시브 대비 `+0.14%p`는 관측 차이이며, ² `PriorWin_Fixed_Snapshot`은 사전표본 평균 목표 약 `2.61배`를 본표본에 고정 적용해 실현 배율 `2.29배`를 기록했다.

- **역할 분담**: 국채토큰 자체가 청산을 줄이는 것이 아니다. **`5%` 현금 버퍼 + `AlphaL` 2레그 자가충당 비상감액**이 청산(`7건 → 0건`)과 낙폭(`-1.78% → -0.24%`)을 막고, **BUIDL/OES 담보**가 보수적 레버리지·유휴 자본의 기회비용(`+1.75%p` vs USDT)을 보전한다.
- **5일 Paired Block Bootstrap (5,000회)**: 주력 `Fedwire_AlphaL`은 `Fixed_4x` 대비 본표본 연 **`+1.93%p`**(`[+0.53, +3.63]`) · 청산일 **`-7.0일`**(`[-13.0, -2.0]`), 사전 위기 스트레스(`2021-04 ~ 2024-03`) 연 **`+3.01%p`**(`[+0.72, +5.77]`) · 청산일 **`-24.0일`**(`[-35.0, -14.0]`)으로 수익과 청산일 모두 유의하게 개선했다. 비상감액 단독 증분(`AlphaL − TopUpOnly`)은 본표본 `+0.91%p`(`[-0.01, +2.31]`) · `-3.0일`(`[-7.0, 0.0]`)로 0을 포함하나, 위기 3일 개별 제외(LOO) 시 3/3 양수(`+0.32~+0.79%p`, `-2일`)였고 스트레스에서는 청산일 **`-6.0일`**(`[-11.0, -2.0]`) 감소가 유의했다.
- **실측 `BUIDL_eth` 211일 교차검증 (`2026-04-04 ~ 2026-10-31`)**: DeFiLlama 실측 `BUIDL_eth` 일별 APY(D+1 지연)와 `DTB3 - 20bp` 프록시의 Full OES 25bp 누적수익 차이는 **`2.5bp`**(`1.459%` vs `1.434%`, 청산 0건)였다. 해당 침체기 실측 Full OES는 동일 25bp 수탁비 패시브(`1.821%`)보다 `-38.7bp` 낮았으나 무이자 USDT(`0.362%`) 대비 **`+107.2bp`** 하방을 방어했다.
- **핵심 한계**: 극한 위기장(`2021-04 ~ 2024-03`)에서 2레그 비상감액만 `+1h` 지연(`EmergLag1h`)하면 성과가 `5.42% · 2건 → 3.03% · 4건`으로 악화되므로 실전에서는 실시간 자동화 집행이 필수다. `5%` 버퍼는 사전표본 근거를 갖되 본표본 열람 후 재검토한 이력이 있어 `{0, 2, 5, 7.5, 10}%` 전체 민감도를 [상세 보고서](docs/executive_summary.md)에 병기한다.

---

## 팀원 코드 검토 및 보강 가이드 (핵심 6개 파일)

저장소에는 과거 15종(미국주식+크립토) 탐색 코드도 보존되어 있으나, **최종 크립토 연구 검토·보강 시 아래 6개 파일만 보시면 됩니다.**

| 순서 | 파일 경로 | 역할 | 팀원 검토 · 보강 포인트 |
|---:|---|---|---|
| 1 | [src/finda_perp/strategies/common_capital.py](src/finda_perp/strategies/common_capital.py) | 공통 자본 원장 · 청산 · 2레그 비상감액 엔진 | 온레저 시장충격(`_impact_rate`), 계층 MMR(`_mm_req`), `emerg_topup_queue` / `emerg_delev_queue` 분리, 현금·토큰·증거금 NAV 보존식 검토 |
| 2 | [src/finda_perp/experiments/crypto_dynamic_collateral.py](src/finda_perp/experiments/crypto_dynamic_collateral.py) | Krestenko 위험예산 · 버퍼 그리드 · 시기 분해 | 180일 변동성·`alpha_upper`/`alpha_lower` 계산(공표 파라미터 무튜닝), 펀딩 진입/청산 규칙 보강 여지 검토 |
| 3 | [src/finda_perp/experiments/crypto_conference_validation.py](src/finda_perp/experiments/crypto_conference_validation.py) | 최종 온레저 `$10M` · 계층 MMR · 실측 BUIDL · LOO | 바이낸스 브래킷 로딩, 211일 `BUIDL_eth` 중첩 비교, 5일 `Paired Block Bootstrap` & LOO 산출 검토 |
| 4 | [data/manifests/binance_mmr_brackets_snapshot.json](data/manifests/binance_mmr_brackets_snapshot.json) | `2026-12-10` 바이낸스 공식 USDT-M 계층 MMR | 5종목 구간 경계(`notionalFloor/Cap`, `maintMarginRatio`, `cum`) 교차 확인 |
| 5 | [tests/test_crypto_dynamic_collateral.py](tests/test_crypto_dynamic_collateral.py) | 핵심 인과성·회계·지연 회귀 테스트 (8개) | 동시봉 변조 무영향, `qvol_prev` 누락 시 `ValueError`, 격리 지연, MMR 연속성 검증 |
| 6 | [notebooks/04_crypto_dynamic_collateral_krestenko.ipynb](notebooks/04_crypto_dynamic_collateral_krestenko.ipynb) | 발표·시각화용 전체 결과 재현 노트북 | CSV 즉시 로딩(`RUN_FRESH=False`), 발표용 차트·표 보강 작업 공간 |

---

## 빠른 실행 (3줄)

```bash
# 0. 환경 설치 (최초 1회)
python3 -m venv .venv && source .venv/bin/activate && pip install -e ".[dev]"

# 1. 단위 테스트 (크립토 핵심 8개 + 전체 원장 회귀 100개)
pytest -q

# 2. 최종 학회 온레저 검증 ($10M · 계층 MMR · 실측 BUIDL · Bootstrap/LOO)
python -m finda_perp.experiments.crypto_conference_validation

# 3. 버퍼 그리드({0,2,5,7.5,10}%) 및 Era2/Era3 시기 분해 (평면 0.5% MMR 기준)
python -m finda_perp.experiments.crypto_dynamic_collateral
```

노트북 실행: `jupyter lab notebooks/04_crypto_dynamic_collateral_krestenko.ipynb`

---

## 문서 및 아카이브

- [최종 크립토 연구 요약 · 발표 구성안](docs/executive_summary.md)
- [코드·회계·인과성 감사 기록](docs/verification_audit_log.md)
- [담보 회계분해 및 격리마진 생존 경계](docs/collateral_accounting_and_margin_bounds.md)
- [데이터 계약 및 Zero Look-Ahead 규칙](docs/data_contracts.md)
- *참고 (과거 탐색 아카이브)*: 미국주식·ETF 10종 혼합 및 15종 통합 원장 탐색 기록은 [docs/archive_equity_15asset_summary.md](docs/archive_equity_15asset_summary.md)와 기존 `common_capital_*` / `equity_*` 모듈·노트북(`01~03`)에 보존되어 있다.
