"""回测引擎：信号截面选股 → 信号日收盘出信号 → 次日收盘成交 → 持有至下次成交。

- 调仓频率 D（每日）/ W（每周最后交易日）/ M（每月最后交易日）
- 权重仅 equal（YAGNI：其他权重方案等真有需求再加）
- 总仓位可由 exposure 控制（0~1，其余留现金），不传=满仓
- **T+1 成交**：信号日 t 用 t 收盘数据选股，仓位在 t 的下一交易日收盘成交
  （信号日收盘与成交同日=零延迟前视；信号在最后交易日则无成交日、不建仓）
- 净值：成交间每股 buy-and-hold，组合 = 仓位×持仓增长均值 + (1-仓位)×现金
- 成本：cost_bps × 证券成交名义（买/卖各按单边费率收），现金腿不计费；
  turnover 字段仍报计划口径单边换手率 Σ|Δw|/2（含现金腿）
- **涨跌停/停牌（框架级支持）**：可选 `can_buy` / `can_sell` 掩码（date×code 布尔，
  False=当日不可成交）——涨停不可买、跌停不可卖、停牌两侧皆不可；
  未成交的腿**顺延**逐日重试，直到成交或被下一次调仓目标覆盖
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


def _mask_ndarray(mask, close):
    """可选 date×code 可交易掩码 → 与 close 对齐的 bool 二维数组（缺失当 True）。"""
    if mask is None:
        return None
    return (mask.reindex(index=close.index, columns=close.columns)
            .fillna(True).astype(bool).to_numpy())


def run_backtest(close, signal, spec, benchmark=None,
                 start=None, end=None, can_buy=None, can_sell=None) -> BacktestResult:
    """close: date×code 复权价；signal: date×code 打分(NaN=不可选)。

    每个调仓日 t 用 signal 截面(非NaN)降序取 top_n，等权建仓，
    **在 t 的下一交易日收盘成交**（T+1），持有到下一次成交日。
    spec.exposure 控制总仓位（0~1，其余留现金）：float 固定，或 date→仓位 Series
    （如择时模型输出；每个调仓日取 ≤t 的最后一个值）。

    can_buy / can_sell：可选 date×code 布尔宽表，False=当日不可成交（缺失=True）。
    - 涨停不可买 → can_buy=False；跌停不可卖 → can_sell=False；停牌两侧皆 False
    - 收盘价缺失（NaN）自动视为不可成交
    - 未成交的腿**顺延**：之后每个交易日重试，卖单先于买单；买单受可用现金约束
      （现金不足部分成交、余量继续挂单），直到成交或被下一次调仓目标覆盖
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
    can_buy = _mask_ndarray(can_buy, close)
    can_sell = _mask_ndarray(can_sell, close)

    # 候选调仓日中只保留 signal 截面有可选标的的日子
    reb, picks, turns, ns, exps = [], [], [], [], []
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
        reb.append(t)
        picks.append(ch)
        ns.append(k)
        exps.append(exp)
        prev_w = w

    if not reb:
        raise ValueError('no valid rebalance date with signal')
    reb = pd.DatetimeIndex(reb)

    # 净值：信号日前空仓(nav=1)；**T+1 收盘成交**；逐日盯市 + 股数记账
    # （支持涨跌停/停牌顺延）。卖单先于买单；未成交的腿挂 pending，
    # 之后每天重试，直到成交或被下一次调仓目标覆盖；现金=1-持仓市值。
    idx = close.index
    px = close.ffill()
    Pm = px.to_numpy(dtype=float)
    ok = close.notna().to_numpy()          # 收盘价缺失（停牌/未上市）→ 不可成交
    col = {c: j for j, c in enumerate(px.columns)}
    plans = {int(idx.searchsorted(t, side='right')): i for i, t in enumerate(reb)}
    rate = spec.cost_bps / 1e4
    eps = 1e-12

    cash = 1.0
    qty: dict[str, float] = {}
    pending: list[tuple[str, str, float]] = []      # (side, code, shares)
    nav_arr = np.empty(len(idx), dtype=float)

    def _tradable(i, j, side):
        if not ok[i, j]:
            return False
        m = can_buy if side == 'buy' else can_sell
        return True if m is None else bool(m[i, j])

    for i in range(len(idx)):
        if i in plans:                     # 新调仓目标（信号日 t 的次日）
            pi = plans[i]
            ch, e = picks[pi], exps[pi]
            val = cash + sum(q * Pm[i, col[c]] for c, q in qty.items())
            tgt = {c: e / len(ch) for c in ch} if ch else {}
            pending = []
            for c in sorted(set(qty) | set(tgt)):
                price = Pm[i, col[c]]
                want = tgt[c] * val / price if (c in tgt and price > 0) else 0.0
                cur = qty.get(c, 0.0)
                if cur - want > eps:
                    pending.append(('sell', c, cur - want))
                elif want - cur > eps:
                    pending.append(('buy', c, want - cur))
        if pending:                        # 成交 + 未成交腿顺延重试
            traded = 0.0
            left = []
            for side in ('sell', 'buy'):
                for sd, c, sh in pending:
                    if sd != side:
                        continue
                    j = col[c]
                    price = Pm[i, j]
                    if sh <= eps or not (price > 0) or not _tradable(i, j, side):
                        left.append((sd, c, sh))
                        continue
                    if side == 'sell':
                        exec_sh = min(sh, qty.get(c, 0.0))
                        if exec_sh <= eps:
                            continue
                        qty[c] -= exec_sh
                        if qty[c] <= eps:
                            del qty[c]
                        cash += exec_sh * price
                    else:
                        if cash <= eps:
                            left.append((sd, c, sh))
                            continue
                        exec_sh = min(sh, cash / price)
                        if exec_sh <= eps:
                            left.append((sd, c, sh))
                            continue
                        qty[c] = qty.get(c, 0.0) + exec_sh
                        cash -= exec_sh * price
                    traded += exec_sh * price
                    if sh - exec_sh > eps:
                        left.append((sd, c, sh - exec_sh))
            if traded > 0:
                cash -= traded * rate       # 单边费率×成交名义（现金可能因费用略负）
            pending = left
        nav_arr[i] = cash + sum(q * Pm[i, col[c]] for c, q in qty.items())

    nav = pd.Series(nav_arr, index=idx, dtype=float)
    turnover = pd.Series(turns, index=reb, name='turnover')
    n_picks = pd.Series(ns, index=reb, name='n_picks')
    exposure = pd.Series(exps, index=reb, name='exposure')
    bench = _norm_bench(benchmark, close.index) if benchmark is not None else None
    return BacktestResult(nav=nav, dates=close.index, picks=dict(zip(reb, picks)),
                          turnover=turnover, n_picks=n_picks, benchmark=bench,
                          exposure=exposure)
