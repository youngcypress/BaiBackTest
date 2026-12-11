"""端到端示例：合成 30 只股票 × 3 年日价 → 20 日动量 → 月调仓前 20%。

直接运行：python examples/momentum_demo.py（纯合成数据，零外部依赖）
"""
import dataclasses
import os
import sys
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from strategy_kit import (BacktestSpec, PaperBook, risk_metrics,  # noqa: E402
                          risk_return_table, run_backtest, window_returns)


def main():
    # ---- 1. 合成数据 ----
    rng = np.random.default_rng(42)
    dates = pd.bdate_range('2022-01-03', '2024-12-31')
    codes = [f'{i:06d}.SZ' for i in range(1, 31)]
    rets = rng.normal(0.0004, 0.015, size=(len(dates), len(codes)))
    close = pd.DataFrame(10 * np.cumprod(1 + rets, axis=0),
                         index=dates, columns=codes)

    # ---- 2. 信号 + 回测 ----
    signal = close.pct_change(20)                       # 20 日动量
    spec = BacktestSpec(rebalance='M', top_n=0.2, cost_bps=5)
    # 等权基准须用收益净值：(1+日收益均值).cumprod()；close.mean(axis=1) 是价格均值，不是组合净值
    bench = (1 + close.pct_change().mean(axis=1)).cumprod()
    res = run_backtest(close, signal, spec, benchmark=bench)

    print('== risk_metrics ==')
    for k, v in risk_metrics(res.nav).items():
        print(f'  {k}: {v}')
    print('== window_returns ==')
    for k, v in window_returns(res.nav).items():
        print(f'  {k}: {v:.2%}' if v is not None else f'  {k}: None')
    print('== risk_return_table（策略行 · 5 窗）==')
    for row in risk_return_table(res.nav, res.benchmark)['rows']:
        vals = ' | '.join('None' if v is None else f'{v:.4f}'
                          for v in row['series'][0]['values'])
        print(f'  {row["metric"]:<8} {vals}')
    print(f'== 调仓 {len(res.picks)} 次，末期 {len(list(res.picks.values())[-1])} 只，'
          f'累计单边换手 {res.turnover.sum():.2f}')

    # ---- 3. 实盘模拟账本全流程 ----
    d0, d1 = dates[-2], dates[-1]
    last = list(res.picks.values())[-1]
    target = {c: 1.0 / len(last) for c in last}
    with tempfile.TemporaryDirectory() as td:
        book = PaperBook.create(td, 'momentum_demo', dataclasses.asdict(spec),
                                initial_cash=1_000_000.0)
        book.set_target(d0, target)
        orders = book.rebalance(d0, {c: float(close.at[d0, c]) for c in target})
        book.mark(d1, {c: float(close.at[d1, c]) for c in target})
        rep = book.report()
        print('== paper ==')
        print(f'  订单 {len(orders)} 笔，总资产 {rep["total_value"]:,.2f}，'
              f'现金 {rep["cash"]:,.2f}，持仓 {len(rep["positions"])} 只，'
              f'成立以来 {rep["ret_since_inception"]:.4%}，'
              f'ledger {len(book.ledger)} 行')


if __name__ == '__main__':
    main()
