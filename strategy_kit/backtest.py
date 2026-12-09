"""回测引擎：信号截面选股 → 调仓日等权建仓 → 持有至下一调仓日。

- 调仓频率 D（每日）/ W（每周最后交易日）/ M（每月最后交易日）
- 权重仅 equal（YAGNI：其他权重方案等真有需求再加）
- 净值：调仓间每股 buy-and-hold，组合 = 持仓内增长曲线均值
- 成本：cost_bps × 单边换手，在调仓日从净值扣除
"""
import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class BacktestSpec:
    rebalance: str = 'M'      # 'D'|'W'|'M'
    top_n: object = 0.1       # int=固定只数；float(0,1]=比例（ceil 取整）
    weight: str = 'equal'     # 仅支持 equal
    cost_bps: float = 0.0     # 单边调仓成本(bps)


@dataclass
class BacktestResult:
    nav: pd.Series            # 日频组合净值
    dates: pd.DatetimeIndex
    picks: dict               # {调仓日: [代码,...]}
    turnover: pd.Series       # 每次调仓换手率 sum|Δw|/2
    n_picks: pd.Series
    benchmark: pd.Series | None = None  # 归一到同起点的基准净值（可选）


def _reb_dates(idx: pd.DatetimeIndex, freq: str) -> pd.DatetimeIndex:
    """候选调仓日：D=每个交易日，W=每周最后交易日，M=每月最后交易日。"""
    if freq == 'D':
        return idx
    s = pd.Series(idx, index=idx)
    if freq == 'W':
        iso = idx.isocalendar()
        keys = idx.year * 100 + iso.week.values  # 跨年周不串
    elif freq == 'M':
        keys = idx.to_period('M')
    else:
        raise ValueError(f'unknown rebalance freq: {freq}')
    return pd.DatetimeIndex(pd.Series(idx, index=keys).groupby(level=0).max())


def _norm_bench(bench, index: pd.DatetimeIndex) -> pd.Series:
    """基准（日收益或日净值）→ 归一到同起点的日净值，对齐策略日历。"""
    b = pd.Series(bench, dtype=float)
    if not isinstance(b.index, pd.DatetimeIndex):
        b.index = pd.to_datetime(b.index)
    b = b.sort_index()
    # 判日收益 vs 日净值：日收益可为负或全是小数；净值恒正且起点多为 1 → max≥1
    if (b < 0).any() or b.max() < 0.35:
        b = (1 + b).cumprod()
    b = b.reindex(index).ffill().bfill()
    return b / b.iloc[0]


def run_backtest(close, signal, spec, benchmark=None,
                 start=None, end=None) -> BacktestResult:
    """close: date×code 复权价；signal: date×code 打分(NaN=不可选)。

    每个调仓日 t 用 signal 截面(非NaN)降序取 top_n，等权建仓持有到下一调仓日。
    """
    if spec.weight != 'equal':
        raise ValueError('only weight="equal" is supported')
    close = close.sort_index()
    # 信号日期常为自然月末标签(可能非交易日, 如 2010-01-31 周日) →
    # 1) 对齐到 ≤ 该日的最后交易日(信号数据截止到此, 无前视) 2) 日频 ffill 持续有效到下次更新
    signal = signal.sort_index()
    pos = close.index.searchsorted(signal.index, side='right') - 1
    signal = signal.loc[pos >= 0]
    signal.index = close.index[pos[pos >= 0]]
    signal = signal[~signal.index.duplicated(keep='last')]
    signal = (signal.reindex(signal.index.union(close.index)).ffill()
              .reindex(close.index))
    signal = signal.reindex(index=close.index, columns=close.columns)
    if start:
        close, signal = close.loc[start:], signal.loc[start:]
    if end:
        close, signal = close.loc[:end], signal.loc[:end]
    if len(close) < 2:
        raise ValueError('not enough trading days after slicing')

    # 候选调仓日中只保留 signal 截面有可选标的的日子
    reb, picks, turns, ns = [], [], [], []
    prev_w: dict[str, float] = {}
    for t in _reb_dates(close.index, spec.rebalance):
        row = signal.loc[t].dropna()
        if row.empty:
            continue
        k = (int(spec.top_n) if isinstance(spec.top_n, (int, np.integer))
             else math.ceil(len(row) * float(spec.top_n)))
        k = max(1, min(k, len(row)))
        ch = row.sort_values(ascending=False).index[:k].tolist()
        w = {c: 1.0 / k for c in ch}
        # 单边换手（首仓从 0 起算）
        to = sum(abs(w.get(c, 0.0) - prev_w.get(c, 0.0))
                 for c in set(w) | set(prev_w)) / 2
        reb.append(t)
        picks.append(ch)
        turns.append(to)
        ns.append(k)
        prev_w = w

    if not reb:
        raise ValueError('no valid rebalance date with signal')
    reb = pd.DatetimeIndex(reb)

    # 净值：首调仓日前空仓(nav=1)；调仓间 buy-and-hold 等权；调仓日扣成本
    px = close.ffill()
    nav = pd.Series(1.0, index=close.index, dtype=float)
    base = 1.0
    bounds = list(reb) + [close.index[-1]]
    for i, t in enumerate(reb):
        seg = px.loc[t:bounds[i + 1]].reindex(columns=picks[i])
        growth = seg.div(seg.iloc[0], axis=1)
        cost = 1.0 - turns[i] * spec.cost_bps / 1e4
        v = base * cost * growth.mean(axis=1)
        if i:
            v = v.iloc[1:]          # 与上段末点重复，去重
            if v.empty:             # 末日即调仓日：持仓 0 天，跳过
                continue
        nav.loc[v.index] = v
        base = float(v.iloc[-1])

    turnover = pd.Series(turns, index=reb, name='turnover')
    n_picks = pd.Series(ns, index=reb, name='n_picks')
    bench = _norm_bench(benchmark, close.index) if benchmark is not None else None
    return BacktestResult(nav=nav, dates=close.index, picks=dict(zip(reb, picks)),
                          turnover=turnover, n_picks=n_picks, benchmark=bench)
