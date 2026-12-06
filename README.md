# 크립토·미국주식 무기한선물 캐리와 국채토큰 담보

크립토와 미국주식·ETF에서 현물 롱·무기한선물 숏 캐리를 운용한다. **고정 배율·VolOnly·쏠림 조절을 적용했을 때, 국채토큰 담보와 현금 버퍼가 비용 후 수익, 자금 부족, 청산 위험을 어떻게 바꾸는가?** 같은 주문에서 발생하는 담보 이자와, 현금 가용성이 체결을 바꾸면서 생기는 손익을 각각 측정한다.

## 통합 실험 결과

크립토 5종과 미국주식·ETF 11종에 자산군별 초기자본을 50:50으로 배분했다. 아래는 2026년 5월 18일 미국 종가부터 10월 30일 종가까지 115개 수익구간, BUIDL 대기이자와 거래소 현금 목표 2%를 적용한 모의 결과다.

| 캐리 주문 규모 | 기간 순수익률 | 초과 샤프 | 일별 ES95 손실 | 종목별 강제청산 합계 |
|---|---:|---:|---:|---:|
| 고정 4배 | 2.087% | 1.22 | 0.052% | 6건 |
| VolOnly (과거 변동성, 상한 4배) | 2.080% | 1.45 | 0.031% | 3건 |
| 쏠림 극단에서 두 레그 절반 | 1.942% | 0.73 | 0.050% | 6건 |

- **전략**. VolOnly는 고정 4배와 기간 수익이 비슷했고 꼬리손실이 작았다. 쏠림 규칙은 두 노출 대조군에 대한 채택 기준을 통과하지 못했다. 크립토 VolOnly의 평균 숏 명목은 해당 자산군 NAV의 1.59%였고 청산 차이 3건은 모두 레버리지 ETF SOXL에서 나왔다. SOXL 제외 주식 10종에서는 두 정책 모두 3건이었다.
- **담보**. VolOnly의 주문·잔고를 고정하면 165일 동안 BUIDL 이자는 초기자본의 대기자금 0.872%, 증거금 0.129%였다. 증거금 셀은 기관 담보 인정 시나리오다. 동일한 이체 제약에서 USDT·USYC·BUIDL 모두 2% 버퍼의 청산은 3건이었다.
- **추가 기간**. 규칙·계좌를 이어 운용한 10월 30일 종가~11월 20일 종가의 15개 구간에서 VolOnly는 +0.260%·청산 0건, 고정 4배는 +0.093%·1건, 쏠림은 −0.015%·1건이었다.

실현 노출, 짝지은 검정, 버퍼·공유 풀 비교 및 표본 한계는 [통합 연구 결과](docs/executive_summary.md)에 정리했다. 운용 선례와 현금 버퍼의 산정 근거는 [선행연구 평가](docs/research_design.md#5-선행연구와-현업-운용에-비춘-평가)에, 장기 크립토 기준선과 방향성 쏠림 롱숏·주문흐름은 [개별 실험 결과](docs/empirical_results_v1.md)에 정리했다.

## 디렉터리 구조

```text
finda-perp-collateral/
├── README.md
├── pyproject.toml
├── requirements.txt
├── .gitignore
├── configs/
│   ├── crypto_arb.toml          # ③ BTC·ETH 현선물 캐리 기준선 및 P0 실행 파라미터
│   ├── equity_factors.toml      # ①②④ 주식 무기한 레짐 경계 및 사전 고정 임계값
│   └── collateral_paths.toml    # 비미국 $10M 기관 담보 경로 (USDT/BFUSD/RWUSD/BUIDL/USYC/OES)
├── docs/
│   ├── executive_summary.md       # 팀원·독자용 핵심 결론 쉬운 요약 및 3-구간 타임라인
│   ├── research_design.md         # 통합 연구 설계안 · 모듈 명세 · 후속 검증 계획
│   ├── empirical_results_v1.md    # 실증 결과 요약 (Carry 2×2 · Fedwire · 실측 RWA · VolCap4 · 주식 무기한)
│   ├── verification_audit_log.md  # 코드·회계·통계 P0/P1 감사 및 수정·주장 제한 기록
│   ├── data_contracts.md          # Zero Look-Ahead 계약 · Binance 공개 수집 경로 · 레짐 경계
│   └── collateral.md              # 국채토큰 담보 경로 · 온체인 풀 감사 · 정확 마진 상한식
├── src/finda_perp/
│   ├── collateral/              # calendar.py (공식 Fedwire), ledger.py, buffer.py
│   ├── data_sources/            # binance_crypto.py, binance_tradfi.py
│   ├── strategies/              # arb_replication.py, carry_sim.py, equity_carry_sim.py, crowding.py
│   ├── evaluation.py            # Newey-West HAC, Excess Sharpe, Block Bootstrap, McNemar/Fisher
│   └── experiments/
│       ├── collateral_v5.py                     # Fedwire · USYC 면제 · 풀 우선 체결 · SGOV 기준선
│       ├── carry_p0_2x2.py                      # P0 수정 캐리 레버리지 곡선 & 고정경로 2×2 분해
│       ├── carry_robustness_and_empirical.py    # Fedwire 청산 검정 · 2026 실측 RWA APY · 5종목 강건성
│       ├── carry_vol_only.py                    # 5종목 VolOnly/VolCap4 동적 레버리지 & 외표본 대조군 검정
│       ├── carry_dynamic_buffer_and_unwind.py   # 두-계정 거래소 현금 버퍼 프론티어 & 현물 매각 민감도
│       ├── joint_carry_overlay.py              # 두 시장의 캐리 규모·담보·버퍼 결합 검정
│       ├── equity_carry_and_shared_pool.py      # Window 3 미국주식·ETF 캐리(T+1) & 크립토·주식 동적 공유 풀
│       ├── equity_crowding_backtest.py          # 2026 바이낸스 주식 무기한 ①②④ 백테스트 및 부트스트랩
│       └── audit_binance_coverage.py            # Binance TradFi 활성 종목 및 Vision 5분 OI 커버리지 감사
├── data/
│   ├── manifests/               # 원자료 SHA-256 해시 및 Binance 커버리지 감사 manifest (Git 추적)
│   └── raw/                     # 로컬 원자료 캐시 (.gitignore 제외)
├── results/
│   ├── benchmarks/              # 기준선 산출물 SHA-256 manifest
│   └── runs/                    # 실행 결과 출력 (.gitignore 제외)
└── tests/
    ├── fixtures/sample_event_driven.csv
    ├── test_carry_sim.py
    ├── test_collateral_and_calendar.py
    ├── test_equity_carry.py
    └── test_evaluation_and_crowding.py
```

---

## 빠른 시작

통합 실험에는 크립토 5종의 시간봉·금리, 11종의 현물·마크·펀딩, 주식 쏠림 횡단면, BUIDL·USYC·Aave 금리의 로컬 원자료가 필요하다. 크립토 쏠림용 Binance Vision 자료와 11월 크립토 연장분은 누락 시 내려받는다. 실행 결과는 `results/runs/joint_carry_overlay/`에 생성된다. [결과 파일 검증 해시](results/benchmarks/manifest.json)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# 1. 단위 테스트 (원장 불변조건 · Fedwire 달력 · 격리마진 공식 · 캐리 시뮬레이터 · 평가 지표)
pytest -v

# 통합 실험 및 11월 연장 검증
python -m finda_perp.experiments.joint_carry_overlay

# 2. 크립토 캐리 P0 레버리지 곡선 및 고정경로 2×2 분해 (로컬 패널 필요)
python -m finda_perp.experiments.carry_p0_2x2

# 3. Fedwire 청산 유의성 검정 · 2026 실측 RWA APY · 5종목 강건성
python -m finda_perp.experiments.carry_robustness_and_empirical

# 4. 5종목 VolOnly/VolCap4 동적 레버리지 및 거래소 현금 버퍼 프론티어 · 매각 민감도
python -m finda_perp.experiments.carry_vol_only
python -m finda_perp.experiments.carry_dynamic_buffer_and_unwind

# 5. Window 3 (2026) 미국주식·ETF 현선물 캐리(T+1) 및 크립토·주식 동적 공유 풀 통제 비교
python -m finda_perp.experiments.equity_carry_and_shared_pool

# 6. 2026 바이낸스 주식 무기한 ①②④ 백테스트 및 VolOnly 대조 검정
python -m finda_perp.experiments.equity_crowding_backtest

# 7. 유동성 버퍼 · 공식 Fedwire · 풀 우선 체결 기준선 (로컬 data/raw/rwa 및 legacy_ps 캐시 필요)
python -m finda_perp.experiments.collateral_v5
```

---

## 재현성 및 시각 규칙

- 신호는 `available_at <= decision_ts < fill_ts`를 기준으로 구성한다. 주식은 뉴욕 15시 수량 결정·16시 모의 체결, 토큰 금리는 전일 자료를 사용한다. DTB3에는 역방향 보간을 적용하지 않는다.
- `data/raw/` 및 `results/runs/`는 Git에서 제외하고, [data/manifests/data_manifest.json](data/manifests/data_manifest.json)과 [data/manifests/binance_coverage.json](data/manifests/binance_coverage.json)으로 출처와 무결성 해시를 관리합니다.
