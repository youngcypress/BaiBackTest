"""strategy-kit：极简策略回测 + 实盘模拟框架（pandas/numpy only）。"""
from .backtest import BacktestResult, BacktestSpec, run_backtest
from .data import DailyPanel, etf_daily, fund_nav_daily, stock_daily
from .factors import (neutralize, preprocess, standardize, t1_effective,
                      ts_percentile, winsorize)
from .metrics import (event_study, risk_metrics, risk_return_table,
                      sharpe_significance, window_returns)
from .paper import PaperBook
from .pool import etf_pool, fund_pool, index_members, stock_pool
from .timing import (TimingResult, TimingSpec, evaluate_timing_panel,
                     evaluate_timing_signal)

__version__ = '0.2.0'

__all__ = [
    'DailyPanel', 'stock_daily', 'etf_daily', 'fund_nav_daily',
    'stock_pool', 'index_members', 'etf_pool', 'fund_pool',
    'BacktestSpec', 'BacktestResult', 'run_backtest',
    'risk_metrics', 'window_returns', 'risk_return_table', 'event_study',
    'sharpe_significance',
    'PaperBook',
    'winsorize', 'standardize', 'neutralize', 'ts_percentile',
    't1_effective', 'preprocess',
    'TimingSpec', 'TimingResult', 'evaluate_timing_signal', 'evaluate_timing_panel',
]
