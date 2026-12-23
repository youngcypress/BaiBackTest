"""回测引擎：信号截面选股 → 信号日收盘出信号 → 次日收盘成交 → 持有至下次成交。

- 调仓频率 D（每日）/ W（每周最后交易日）/ M（每月最后交易日）
- 权重仅 equal（YAGNI：其他权重方案等真有需求再加）
- 总仓位可由 exposure 控制（0~1，其余留现金），不传=满仓
- **T+1 成交**：信号日 t 用 t 收盘数据选股，仓位在 t 的下一交易日收盘成交
  （信号日收盘与成交同日=零延迟前视；信号在最后交易日则无成交日、不建仓）
- 净值：成交间每股 buy-and-hold，组合 = 仓位×持仓增长均值 + (1-仓位)×现金
- 成本：cost_bps × 证券成交名义 Σ|Δw_证券|（买卖双腿各按单边费率收，现金腿不计费），
  在成交段从净值扣除；turnover 字段仍报单边换手率 Σ|Δw|/2（含现金腿）
"""
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class BacktestSpec:
    rebalance: str = 'M'      # 'D'|'W'|'M'
    top_n: object = 0.1       # int=固定只数；float(0,1]=比例（ceil 取整）
    weight: str = 'equal'     # 仅支持 equal
    cost_bps: float = 0.0     # 单边费率(bps)：按证券成交名义 Σ|Δw| 双边各收
    exposure: object = 1.0    # 总仓位 0~1（其余现金）；float 或 date→仓位 Series


@dataclass
class BacktestResult:
    nav: pd.Series            # 日频组合净值
    dates: pd.DatetimeIndex
    picks: dict               # {调仓日: [代码,...]}
    turnover: pd.Series       # 每次调仓单边换手率 sum|Δw|/2（含现金腿）
    n_picks: pd.Series
    benchmark: pd.Series | None = None  # 归一到同起点的基准净值（可选）
    exposure: pd.Series | None = None   # 每次调仓时的总仓位（可选）


def _reb_dates(idx: pd.DatetimeIndex, freq: str) -> pd.DatetimeIndex:
    """候选调仓日：D=每个交易日，W=每周最后交易日，M=每月最后交易日。"""
    if freq == 'D':
        return idx
    s = pd.Series(idx, index=idx)
    if freq == 'W':
        iso = idx.isocalendar()
        keys = iso.year.values * 100 + iso.week.values  # ISO年：用自然年会让跨年周(如2010-01-01属ISO 2009-W53)倒序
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


def _exposure_at(exp, t) -> float:
    """总仓位：float 原样返回；Series 取 ≤t 的最后一个值（无则满仓）。"""
    if not hasattr(exp, 'index'):
        return min(max(float(exp), 0.0), 1.0)
    s = exp.sort_index().loc[:t]
    if s.empty or pd.isna(s.iloc[-1]):
        return 1.0
    return min(max(float(s.iloc[-1]), 0.0), 1.0)


def run_backtest(close, signal, spec, benchmark=None,
                 start=None, end=None) -> BacktestResult:
    """close: date×code 复权价；signal: date×code 打分(NaN=不可选)。

    每个调仓日 t 用 signal 截面(非NaN)降序取 top_n，等权建仓，
    **在 t 的下一交易日收盘成交**（T+1），持有到下一次成交日。
    spec.exposure 控制总仓位（0~1，其余留现金）：float 固定，或 date→仓位 Series
    （如择时模型输出；每个调仓日取 ≤t 的最后一个值）。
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
    reb, picks, turns, trades, ns, exps = [], [], [], [], [], []
    prev_w: dict[str, float] = {}
    for t in _reb_dates(close.index, spec.rebalance):
        if close.index.searchsorted(t, side='right') >= len(close.index):
            continue                        # T+1：信号在最后交易日无成交日，不建仓
        row = signal.loc[t].dropna()
        if row.empty:
            continue
        k = (int(spec.top_n) if isinstance(spec.top_n, (int, np.integer))
             else math.ceil(len(row) * float(spec.top_n)))
        k = max(1, min(k, len(row)))
        ch = row.sort_values(ascending=False).index[:k].tolist()
        exp = _exposure_at(spec.exposure, t)
        w = {c: exp / k for c in ch}
        w['__cash__'] = 1.0 - exp        # 现金也计入换手率（降仓=卖出）
        # sorted 保浮点求和顺序确定（见 README 踩坑 1）
        keys = sorted(set(w) | set(prev_w))
        deltas = [abs(w.get(c, 0.0) - prev_w.get(c, 0.0)) for c in keys]
        turns.append(sum(deltas) / 2)      # 报表口径：单边换手率（含现金腿）
        # 成本口径：证券成交名义（买+卖双腿×单边费率），现金腿不收费
        trades.append(sum(d for c, d in zip(keys, deltas) if c != '__cash__'))
        reb.append(t)
        picks.append(ch)
        ns.append(k)
        exps.append(exp)
        prev_w = w

    if not reb:
        raise ValueError('no valid rebalance date with signal')
    reb = pd.DatetimeIndex(reb)

    # 净值：信号日前空仓(nav=1)；**T+1 成交**——信号日 t 的仓位在次日收盘成交，
    # 成交间 buy-and-hold 等权；成交段扣成本 cost_bps × 证券成交名义
    # 仓位 <1 的部分为现金（收益 0）：v = 仓位×持仓增长均值 + (1-仓位)
    idx = close.index
    fills = [idx[idx.searchsorted(t, side='right')] for t in reb]   # 各信号日的成交日
    px = close.ffill()
    nav = pd.Series(1.0, index=close.index, dtype=float)
    base = 1.0
    for i, t in enumerate(reb):
        f0 = fills[i]                       # 成交日（= 上一段末点，去重见下）
        f1 = fills[i + 1] if i + 1 < len(reb) else idx[-1]
        seg = px.loc[f0:f1].reindex(columns=picks[i])
        growth = seg.div(seg.iloc[0], axis=1)
        cost = 1.0 - trades[i] * spec.cost_bps / 1e4
        e = exps[i]
        v = base * cost * (e * growth.mean(axis=1) + (1.0 - e))
        if i:
            v = v.iloc[1:]          # 与上段末点重复，去重
            if v.empty:             # 成交日即数据末日：持仓 0 天，跳过
                continue
        nav.loc[v.index] = v
        base = float(v.iloc[-1])

    turnover = pd.Series(turns, index=reb, name='turnover')
    n_picks = pd.Series(ns, index=reb, name='n_picks')
    exposure = pd.Series(exps, index=reb, name='exposure')
    bench = _norm_bench(benchmark, close.index) if benchmark is not None else None
    return BacktestResult(nav=nav, dates=close.index, picks=dict(zip(reb, picks)),
                          turnover=turnover, n_picks=n_picks, benchmark=bench,
                          exposure=exposure)
