"""크립토 쏠림 롱숏(메인 신호) 사전등록 상수.

docs/crypto_crowding/preregistration_main_signal.md 와 같은 값이다. 수익률을 보기 전에 고정했다.
바꾸려면 문서의 "변경 기록"에 이유를 먼저 적는다.
"""

from __future__ import annotations

import pandas as pd

# 기간 (UTC)
EXPLORE_START = pd.Timestamp("2022-01-01", tz="UTC")
EXPLORE_END = pd.Timestamp("2024-03-31 23:59:59", tz="UTC")
CONFIRM_START = pd.Timestamp("2024-04-01", tz="UTC")
CONFIRM_END = pd.Timestamp("2026-10-31 23:59:59", tz="UTC")
UNOPENED_START = pd.Timestamp("2026-11-01", tz="UTC")  # 확인 판정 전에는 계산하지 않는다

# 투자 대상
MIN_CROSS_SECTION = 30
MIN_HOURLY_BARS_24H = 20

# 신호
SIGNALS = ("premium", "oi_growth", "acct_ratio", "combined")
PREMIUM_WINDOW_H = 72
OI_GROWTH_DAYS = 3
ACCT_RATIO_WINDOW_H = 72
METRICS_LAG_H = 1  # metrics는 결정 시각 기준 한 시간 전 버킷(22:00~22:59)의 마지막 관측까지만 쓴다

# 포트폴리오
QUANTILE = 0.20
GROSS = 1.0  # 롱 +0.5, 숏 -0.5
HOLDING_DAYS = (1, 3, 7)
DECISION_HOUR_UTC = 0  # 00:00 결정, 00:00~01:00 봉 VWAP 체결

# 비용 (팀원 OI 급감 이벤트 전략과 같은 값)
AUM_USD = 10_000_000.0
BASE_FEE_SIDE = 2.0 / 10_000
STRESS_FEE_SIDE = 5.0 / 10_000
IMPACT_Y = 0.7
IMPACT_HALF = 0.5
SIGMA_WINDOW_H = 24
SIGMA_FALLBACK = 0.005

# 판정
SELECTION_METRIC = "net_sharpe_annualized"
BOOTSTRAP_BLOCKS_DAYS = (5, 30)
BOOTSTRAP_REPS = 10_000
BOOTSTRAP_SEED = 20261220
ONE_SIDED_LEVEL = 0.95

# 해석용 단순 팩터 (상하위 20%, 1일 보유)
CONTROL_MOMENTUM_DAYS = 28
CONTROL_REVERSAL_DAYS = 1
CONTROL_SIZE_DAYS = 30
CONTROL_CARRY_DAYS = 7
