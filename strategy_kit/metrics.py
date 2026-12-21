"""风险收益指标：年化口径统一 periods_per_year=252。"""
import math
from statistics import NormalDist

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
    # maxdd=0（单边上涨/走平）时卡玛无定义 → None（JSON 安全，inf 会炸前端）
    kama = ann / abs(maxdd) if maxdd < 0 else None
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
    calmar = ann / abs(maxdd) if maxdd < 0 else None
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


def sharpe_significance(nav, n_trials: int = 1, trial_sharpes=None,
                        periods_per_year: int = 252) -> dict:
    """夏普的统计显著性：PSR（概率夏普）+ DSR（通缩夏普）。

    借鉴 QuantConnect LEAN / Bailey & López de Prado：挑"最好的一次回测"必然虚高，
    多重检验必须扣掉。DSR 把基准夏普按试验次数 N 上调后再算 PSR：
      SR0 = sqrt(V[SR]) · [(1-γ)Φ⁻¹(1-1/N) + γΦ⁻¹(1-1/(N·e))]，γ=0.5772(Euler)
      PSR(SR*) = Φ( (SR-SR*)·sqrt(n-1) / sqrt(1 - γ3·SR + (γ4-1)/4·SR²) )
    SR 用**单期（日）**夏普；γ3=偏度，γ4=峰度（正态=3）。

    n_trials: 累计尝试过的候选数（mining 池里的轮数）。
    trial_sharpes: 各候选的**日频**夏普列表 → V 用样本方差；不给则用 PSR 方差估计。
                  注意单位：传年化夏普须先 ÷ sqrt(252) 再传（两者差 15.9 倍，
                  V 被放大 252 倍会让 DSR 门槛失真）。
    返回 {'sharpe_ann', 'sr0_ann', 'psr', 'dsr', 'n_trials'}；数据不足时全 None。
    """
    ret = pd.Series(nav, dtype=float).pct_change().dropna()
    n = len(ret)
    out = {'sharpe_ann': None, 'sr0_ann': None, 'psr': None, 'dsr': None,
           'n_trials': int(n_trials)}
    if n < 3:
        return out
    sd = float(ret.std(ddof=1))
    if sd <= 0:
        return out
    sr = float(ret.mean() / sd)                      # 单期夏普
    g3 = float(ret.skew())
    g4 = float(ret.kurt() + 3.0)                     # pandas kurt 是超额峰度
    den = 1.0 - g3 * sr + (g4 - 1.0) / 4.0 * sr * sr
    if den <= 0:
        return out

    def psr(sr_star):
        z = (sr - sr_star) * math.sqrt(n - 1) / math.sqrt(den)
        return float(NormalDist().cdf(z))

    # 夏普估计量的方差：给了候选夏普就用样本方差，否则用 PSR 方差近似
    if trial_sharpes is not None and len(trial_sharpes) > 1:
        v = float(np.var(np.asarray(trial_sharpes, dtype=float), ddof=1))
    else:
        v = den / (n - 1)
    n_t = max(int(n_trials), 1)
    if n_t > 1 and v > 0:
        gamma = 0.5772156649
        nd = NormalDist()
        sr0 = math.sqrt(v) * ((1 - gamma) * nd.inv_cdf(1 - 1 / n_t)
                              + gamma * nd.inv_cdf(1 - 1 / (n_t * math.e)))
    else:
        sr0 = 0.0

    ann = math.sqrt(periods_per_year)
    out.update({'sharpe_ann': sr * ann, 'sr0_ann': sr0 * ann,
                'psr': psr(0.0), 'dsr': psr(sr0)})
    return out


def event_study(signal, close, hold=45, stop=None, step=1):
    """信号事件研究：测单笔收益分布，为离场纪律提供依据（先质量后纪律）。

    signal: date×code bool 宽表（入场触发日）；close: date×code 复权价。
    hold: 最大持有交易日；stop: 峰值回撤止损（None=固定持有）。
    step: 抽样步长（1=全量，7=抽样加速，结果近似）。

    返回 dict：n/胜率/平均收益/盈利均值/亏损均值/盈亏比——
    对照"止损取舍定理"（mining/README）：胜率≥40%且盈亏比≥1.5 的信号
    止损毁期望须固定持有；胜率~33% 的信号止损是保护必须带。
    """
    # 列对齐防御：signal 可能来自更宽的宇宙（如含无行情股），裁剪到 close 宇宙
    if hasattr(signal, 'columns') and hasattr(close, 'columns'):
        signal = signal.reindex(columns=close.columns)
    cv = close.values if hasattr(close, 'values') else close
    rows = np.where(np.asarray(signal.fillna(False) if hasattr(signal, 'fillna')
                               else signal, dtype=bool))
    rets = []
    for k in range(0, len(rows[0]), step):
        ti, ci = rows[0][k], rows[1][k]
        if ti + 1 >= len(cv):
            continue
        px0 = cv[ti + 1, ci]                    # T+1 入场
        if not np.isfinite(px0) or px0 <= 0:
            continue
        peak, r = px0, None
        for h in range(1, hold + 1):
            j = ti + 1 + h
            if j >= len(cv):
                break
            p = cv[j, ci]
            if not np.isfinite(p):
                continue
            peak = max(peak, p)
            hit = stop is not None and p / peak - 1 <= -stop
            if hit or h == hold:
                r = p / px0 - 1
                break
        if r is not None:
            rets.append(r)
    s = pd.Series(rets, dtype=float)
    if s.empty:
        return {'n': 0, 'win_rate': None, 'mean': None,
                'win_mean': None, 'loss_mean': None, 'payoff': None}
    win = s[s > 0]
    loss = s[s <= 0]
    wl = win.mean() if len(win) else 0.0
    ll = loss.mean() if len(loss) else -1e-9
    return {'n': int(len(s)), 'win_rate': float((s > 0).mean()),
            'mean': float(s.mean()), 'win_mean': float(wl),
            'loss_mean': float(ll),
            'payoff': float(abs(wl / ll)) if ll != 0 else None}
