"""风险收益指标：年化口径统一 periods_per_year=252。"""
import numpy as np
import pandas as pd

WINDOWS = ['近1月', '近3月', '今年以来', '近1年', '成立以来']
METRICS = ['收益率', '年化收益率', '年化波动率', '年化夏普比率',
           '最大回撤', '卡玛比率']


def _window_idx(idx, w: str):
    """窗口切片：近1月=22 交易日，近3月=64，今年以来=自然年，近1年=253，成立以来=全区间。"""
    if w == '近1月':
        return idx[-22:]
    if w == '近3月':
        return idx[-64:]
    if w == '今年以来':
        return [d for d in idx if d.year == idx[-1].year]
    if w == '近1年':
        return idx[-253:]
    if w == '成立以来':
        return idx
    raise ValueError(f'unknown window: {w}')


def _seg6(nav: pd.Series) -> list:
    """一段净值 → 6 指标 [收益率, 年化收益率, 年化波动率, 年化夏普, 最大回撤, 卡玛]。"""
    nav = nav.dropna()
    if len(nav) < 2:
        return [None] * 6
    total = float(nav.iloc[-1] / nav.iloc[0] - 1)
    n = len(nav) - 1
    ann = float((1 + total) ** (252 / n) - 1)
    ret = nav.pct_change().dropna()
    vol = float(ret.std() * np.sqrt(252))
    sharpe = ann / vol if vol > 0 else None
    maxdd = float((nav / nav.cummax() - 1).min())
    # maxdd=0（单边上涨/走平）时卡玛无定义 → 给有限值保证全非空
    kama = ann / abs(maxdd) if maxdd < 0 else (float('inf') if ann > 0 else 0.0)
    return [total, ann, vol, sharpe, maxdd, kama]


def risk_metrics(nav, periods_per_year: int = 252) -> dict:
    """全样本 5 指标：ann_ret / ann_vol / sharpe(rf=0) / maxdd / calmar。"""
    nav = pd.Series(nav, dtype=float).dropna()
    ret = nav.pct_change().dropna()
    if len(ret) < 1:
        return {k: None for k in ('ann_ret', 'ann_vol', 'sharpe', 'maxdd', 'calmar')}
    n = len(ret)
    ann = float((nav.iloc[-1] / nav.iloc[0]) ** (periods_per_year / n) - 1)
    vol = float(ret.std() * np.sqrt(periods_per_year))
    sharpe = ann / vol if vol > 0 else None
    maxdd = float((nav / nav.cummax() - 1).min())
    calmar = ann / abs(maxdd) if maxdd < 0 else (float('inf') if ann > 0 else 0.0)
    return {'ann_ret': ann, 'ann_vol': vol, 'sharpe': sharpe,
            'maxdd': maxdd, 'calmar': calmar}


def window_returns(nav) -> dict:
    """近1月/近3月/今年以来/近1年/成立以来 五个窗口的区间收益。"""
    nav = pd.Series(nav, dtype=float).dropna()
    out = {}
    for w in WINDOWS:
        seg = nav.loc[_window_idx(nav.index, w)]
        out[w] = float(seg.iloc[-1] / seg.iloc[0] - 1) if len(seg) >= 2 else None
    return out


def risk_return_table(strat_nav, bench_nav, windows=None) -> dict:
    """5 窗口 × 6 指标 × (策略/基准)，结构与常见基金/策略报告的区间表一致：

    {'windows': [...],
     'rows': [{'metric': str, 'series': [{'name', 'values'}, ...]}, ...]}
    """
    windows = list(windows or WINDOWS)
    s = pd.Series(strat_nav, dtype=float).dropna()
    b = pd.Series(bench_nav, dtype=float)
    if not isinstance(b.index, pd.DatetimeIndex):
        b.index = pd.to_datetime(b.index)
    b = b.sort_index().reindex(s.index).ffill().bfill()
    rows = []
    for i, metric in enumerate(METRICS):
        rows.append({'metric': metric, 'series': [
            {'name': '策略',
             'values': [_seg6(s.loc[_window_idx(s.index, w)])[i] for w in windows]},
            {'name': '基准',
             'values': [_seg6(b.loc[_window_idx(b.index, w)])[i] for w in windows]},
        ]})
    return {'windows': windows, 'rows': rows}
