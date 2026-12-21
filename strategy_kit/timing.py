# -*- coding: utf-8 -*-
"""时序信号体检：判断一条时间序列指标能否预测未来收益（择时 / 市场状态研究）。

与 `factors` + `run_backtest` 的「横截面多资产」框架互补——这里只有一条指标序列 + 一个基准。
不做回测，只回答：**这个指标值不值得信、该怎么用**。

核心口径（全部防前视）：
1. 指标先转**滚动分位** `rolling(roll_win, min_periods=roll_min).rank(pct=True)`。
   原始值含趋势会被污染（实测：收益一致性原始值 IC +0.112 → 分位口径 -0.006）。
2. 未来收益 `f = bench.shift(-h) / bench - 1`，默认前瞻期 horizons=(5, 20, 60, 120)。
3. IC = Spearman(分位, 未来收益)。

判定「通过」的门槛（全部满足）：
  1. 独立样本 n//h ≥ min_indep（前瞻期重叠：690 行跑 120 日只有 5 个独立点，IC 会虚高到 -0.57）
  2. 跨度 ≥ min_years 年（2 个年份的「同号率 100%」没有统计意义）
  3. |IC| ≥ ic_min
  4. **滚动同号占比 ≥ sign_share_min**（500 日窗 / 20 日步长，与全样本 IC 同号）——方向稳不稳
  5. **近 recent_years 年滚动 IC 均值不与全样本反号**——现在还灵不灵
  6. **换基准同向且 |IC_alt| ≥ bench_ic_min**（防「只是大小盘风格」，可选，未给 bench_alt 则跳过）
  7. **置换检验 p ≤ p_max**（打乱指标 rank，非参数显著性）
  8. 档位单调（5 档收益单调或 |spearman|≥0.7）→ 才给「当前分位 → 该档历史胜率」

非线性（单调假设会漏掉极值型）：
- **极值反转 / 极值同向**：U 型（低端+高端都高于中间）或倒 U 型（两端低于中间）
- **单端门槛**：只有最高/最低一档显著偏离中间
- 极值显著性用**置换检验** p_extreme ≤ ext_p_max（不依赖 scipy）
  例：新发基金冰点 Q1 +2.39% vs 狂热 Q5 -1.33%，线性 IC 判死，极值型才是它的定位。

定位 role（与 verdict 独立）：
  '前瞻·单调' | '极值反转' | '极值同向' | '单端门槛' | '弱前瞻' | '状态同步'

用法：
    from strategy_kit import TimingSpec, evaluate_timing_signal, evaluate_timing_panel
    r = evaluate_timing_signal(indicator, bench_close, bench_alt_close=alt)
    print(r.verdict, r.best_h, r.role, r.per_horizon[20]['ic_full'])
    df = evaluate_timing_panel({'ind1': s1, 'ind2': s2}, bench_close)
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .factors import ts_percentile

# verdict 优先级：取各周期中最好的一个（历史不足=没测成，排在「不通过」之后）
V_ORDER = {'通过': 4, '弱': 3, '不通过': 2, '历史不足': 1, '样本不足': 0}

# 极值门槛默认表（收益小数口径，不是百分点）。不在表内的前瞻期按 sqrt(h/20) 缩放兜底。
_EXT_THR = {5: 0.0010, 20: 0.0025, 60: 0.0050, 120: 0.0100}
_ONE_THR = {5: 0.0012, 20: 0.0030, 60: 0.0060, 120: 0.0120}


@dataclass
class TimingSpec:
    """体检参数。默认值来自 A 股市场监控 67 指标的实盘校准。"""
    horizons: tuple = (5, 20, 60, 120)
    roll_win: int = 250          # 滚动分位窗口
    roll_min: int = 120          # 分位最小窗口
    min_n: int = 120             # 样本不足下限
    min_indep: int = 30          # 非重叠独立样本 n//h 下限
    min_years: int = 3           # 跨度年数下限
    ic_min: float = 0.05         # |IC| 门槛
    sign_share_min: float = 0.70  # 滚动同号占比门槛
    p_max: float = 0.05          # 主置换检验 p 门槛
    bench_ic_min: float = 0.03   # 换基准 |IC| 门槛
    buckets: int = 5             # 分档数
    n_perm: int = 200            # 置换次数
    seed: int = 7
    roll_ic_win: int = 500       # 滚动 IC 窗口
    roll_ic_step: int = 20       # 滚动 IC 步长
    recent_years: float = 2.0    # 近 N 年不衰减
    weak_ic: float = 0.03        # 弱前瞻阈值
    ext_p_max: float = 0.05      # 极值置换检验 p 门槛
    ext_thr: object = None       # None=用默认表；float=统一值；dict={h: v}
    one_thr: object = None


@dataclass
class TimingResult:
    verdict: str                 # 通过 / 弱 / 不通过 / 历史不足 / 样本不足
    best_h: int                  # 最好的前瞻期（同等级取更短周期）
    role: str                    # 前瞻·单调 / 极值反转 / 极值同向 / 单端门槛 / 弱前瞻 / 状态同步
    per_horizon: dict            # {h: 单周期体检 dict}
    failed_gates: list = field(default_factory=list)


def _as_series(x, name='x') -> pd.Series:
    s = pd.Series(x, dtype=float, name=name)
    if not isinstance(s.index, pd.DatetimeIndex):
        s.index = pd.to_datetime(s.index)
    return s.sort_index()


def _spearman(a, b) -> float:
    """秩相关（Spearman）"""
    return float(np.corrcoef(pd.Series(a).rank().values,
                             pd.Series(b).rank().values)[0, 1])


def _perm_p(xr, yr, obs, n=200, seed=7) -> float:
    """置换检验 p 值：打乱指标 rank，看 |corr| 超过观测值的比例（入参已 rank）"""
    rng = np.random.default_rng(seed)
    hit = 0
    for _ in range(n):
        if abs(np.corrcoef(rng.permutation(xr), yr)[0, 1]) >= abs(obs):
            hit += 1
    return round((hit + 1) / (n + 1), 4)


def _perm_extreme_p(f, ext_mask, n=200, seed=7) -> float:
    """极值组 vs 中间组差异的置换 p 值（不依赖 scipy）"""
    rng = np.random.default_rng(seed)
    obs = f[ext_mask].mean() - f[~ext_mask].mean()
    hit = 0
    for _ in range(n):
        g = rng.permutation(f)
        if abs(g[ext_mask].mean() - g[~ext_mask].mean()) >= abs(obs):
            hit += 1
    return round((hit + 1) / (n + 1), 4)


def _thr(v, h, default_map) -> float:
    """极值门槛取值：None→默认表，dict→查表（缺档按 sqrt 缩放），float→统一"""
    if v is None:
        v = default_map
    if isinstance(v, dict):
        return float(v.get(h, default_map[20] * (h / 20) ** 0.5))
    return float(v)


def _check_horizon(ind: pd.Series, bench: pd.Series, alt, h: int,
                   spec: TimingSpec) -> dict:
    """单前瞻期体检。"""
    # 0 值污染防线：填充段会让 rank 全挤在最低档（如全A成交额前段为 0）
    s = ind
    if (s == 0).mean() > 0.1:
        s = s[s != 0]
    fwd = bench.shift(-h) / bench - 1
    df = pd.concat([s.rename('x'), fwd.rename('f')], axis=1).dropna()
    n = len(df)
    r = {'h': h, 'n': n, 'start': df.index[0].strftime('%Y%m%d') if n else None}
    if n < spec.min_n:
        r['verdict'] = '样本不足'
        r['failed_gates'] = [f'样本{n}<{spec.min_n}']
        return r

    # 滚动分位（point-in-time）：与 IC 口径一致
    pct = ts_percentile(df['x'], window=spec.roll_win, min_periods=spec.roll_min)
    df = df.assign(pct=pct).dropna()
    if len(df) < spec.min_n:
        r['verdict'] = '样本不足'
        r['failed_gates'] = [f'分位后样本{len(df)}<{spec.min_n}']
        return r

    # 1) rank IC（滚动分位口径）+ 每 h 日采样去重叠（仅参考，不作门槛）
    xr, yr = df['pct'].rank().values, df['f'].rank().values
    ic = float(np.corrcoef(xr, yr)[0, 1])
    sub = df.iloc[::h]
    ic_dec = (float(np.corrcoef(sub['pct'].rank().values,
                                sub['f'].rank().values)[0, 1])
              if len(sub) >= 40 else ic)
    by_year = {}
    for y, g in df.groupby(df.index.year):
        if len(g) >= 40:
            v = g['pct'].rank().corr(g['f'].rank())
            if pd.notna(v):
                by_year[y] = float(v)
    ys = pd.Series(by_year)
    ir = float(ys.mean() / ys.std()) if len(ys) > 1 and ys.std() > 0 else None
    same_sign = float((np.sign(ys) == np.sign(ic)).mean()) if len(ys) else None
    r.update(ic_dec=round(ic_dec, 3), ic_full=round(ic, 3), ic_ir=ir,
             ic_year_pos=same_sign, n_years=int(len(ys)),
             ic_by_year={str(k): round(v, 3) for k, v in by_year.items()})

    # 1a2) 滚动窗口 IC（500 日窗 / 20 步长）→ 同号占比 + 近 2 年 IC
    roll = []
    for st in range(0, len(df) - spec.roll_ic_win + 1, spec.roll_ic_step):
        w = df.iloc[st:st + spec.roll_ic_win]
        v = w['pct'].rank().corr(w['f'].rank())
        if pd.notna(v):
            roll.append((w.index[-1], float(v)))
    rs = pd.Series(dict(roll))
    if len(rs) >= 10:
        r['roll_sign_share'] = round(float((np.sign(rs) == np.sign(ic)).mean()), 3)
        r2 = rs[rs.index >= rs.index.max() - pd.DateOffset(years=spec.recent_years)]
        r['recent_ic'] = round(float(r2.mean()), 3) if len(r2) >= 5 else None
        r['recent_agree'] = bool(r['recent_ic'] is not None
                                 and np.sign(r['recent_ic']) == np.sign(ic))
    else:
        r['roll_sign_share'] = None
        r['recent_ic'] = None
        r['recent_agree'] = None

    # 1b) 换基准同向 + 主置换检验
    if alt is not None:
        fwd_alt = alt.shift(-h) / alt - 1
        d2 = pd.concat([df['pct'], fwd_alt.rename('f2')], axis=1).dropna()
        ic2 = (d2['pct'].rank().corr(d2['f2'].rank())
               if len(d2) >= spec.min_n else np.nan)
        r['ic_alt'] = round(float(ic2), 3) if pd.notna(ic2) else None
        # 换基准要求方向一致且数值也够（|IC|<0.03 属于无信号，不算「同向」）
        r['bench_agree'] = bool(pd.notna(ic2) and np.sign(ic2) == np.sign(ic)
                                and abs(ic2) >= spec.bench_ic_min)
    else:
        r['ic_alt'] = None
        r['bench_agree'] = True          # 未给备选基准则跳过该门
    r['p_value'] = _perm_p(xr, yr, ic, spec.n_perm, spec.seed)

    # 2) 分档（滚动分位 → buckets 档），未来 h 日收益 / 胜率
    B = spec.buckets
    b = np.minimum((df['pct'] * B).astype(int), B - 1)
    g = df.groupby(b)['f']
    ret = g.mean().reindex(range(B))
    win = g.apply(lambda x: (x > 0).mean()).reindex(range(B))
    cnt = g.size().reindex(range(B)).fillna(0)
    r['bucket_ret'] = [round(float(x), 4) if pd.notna(x) else None for x in ret]
    r['bucket_win'] = [round(float(x), 4) if pd.notna(x) else None for x in win]
    r['bucket_n'] = [int(x) for x in cnt]
    mono = ret.dropna()
    r['monotonic'] = bool(mono.is_monotonic_increasing
                          or mono.is_monotonic_decreasing)
    r['mono_rho'] = (float(pd.Series(range(B), index=ret.index)
                           .corr(ret, method='spearman'))
                     if mono.notna().sum() >= max(4, B - 1) else None)

    # 2b) 非线性检验：极值反转 / 单端门槛
    rv = ret.dropna()
    if len(rv) >= 3:
        mid = float(rv.iloc[1:-1].mean())
        ext = float((rv.iloc[0] + rv.iloc[-1]) / 2)
        r['mid_ret'] = round(mid, 4)
        r['ext_ret'] = round(ext, 4)
        r['gap_ext'] = round(ext - mid, 4)
        r['gap_hi'] = round(float(rv.iloc[-1] - mid), 4)
        r['gap_lo'] = round(float(rv.iloc[0] - mid), 4)
        r['u_shape'] = bool(rv.iloc[0] > mid and rv.iloc[-1] > mid)
        r['inv_u'] = bool(rv.iloc[0] < mid and rv.iloc[-1] < mid)
    else:
        r.update(mid_ret=None, ext_ret=None, gap_ext=None, gap_hi=None,
                 gap_lo=None, u_shape=False, inv_u=False)

    # 2c) 极值效应显著性（置换检验，纯 numpy）
    bs = pd.Series(b, index=df.index) if not isinstance(b, pd.Series) else b
    ext_mask = bs.isin([0, B - 1]).values
    f_arr = df['f'].values
    if ext_mask.sum() >= 30 and (~ext_mask).sum() >= 30:
        r['p_extreme'] = _perm_extreme_p(f_arr, ext_mask, spec.n_perm, spec.seed)
    else:
        r['p_extreme'] = None

    # 3) 当前读数（供展示「当前分位 → 该档胜率」）
    cur_pct = float(df['pct'].iloc[-1])
    cur_b = min(int(cur_pct * B), B - 1)
    r['current_pctile'] = round(cur_pct * 100, 1)
    r['current_bucket'] = cur_b
    r['current_value'] = round(float(df['x'].iloc[-1]), 4)
    r['asof'] = df.index[-1].strftime('%Y%m%d')
    recent = df['x'].iloc[-spec.roll_win:]
    r['thr_lo'] = round(float(recent.quantile(0.2)), 4)
    r['thr_hi'] = round(float(recent.quantile(0.8)), 4)
    sel = df[b == cur_b]['f']
    r['current_bucket_win'] = round(float((sel > 0).mean()), 4) if len(sel) >= 30 else None
    r['current_bucket_ret'] = round(float(sel.mean()), 4) if len(sel) >= 30 else None
    r['current_bucket_n'] = int(len(sel))

    # 4) 判定：独立样本 → 跨度 → 质量门 → 定位
    r['indep_n'] = int(len(df) // h)
    if r['indep_n'] < spec.min_indep:
        r['verdict'] = '样本不足'
        r['failed_gates'] = [f'独立样本{r["indep_n"]}<{spec.min_indep}']
        return r
    if r['n_years'] < spec.min_years:
        r['verdict'] = '历史不足'
        r['failed_gates'] = [f'跨度{r["n_years"]}年<{spec.min_years}年']
        return r

    gates = []
    if abs(r['ic_full']) < spec.ic_min:
        gates.append(f'|IC|={abs(r["ic_full"]):.3f}<{spec.ic_min}')
    if (r.get('roll_sign_share') or 0) < spec.sign_share_min:
        gates.append(f'滚动同号{(r.get("roll_sign_share") or 0):.0%}<{spec.sign_share_min:.0%}')
    if not r.get('recent_agree'):
        gates.append('近2年样本不足' if r.get('recent_ic') is None
                     else f'近2年{r["recent_ic"]:+.3f}与全样本反号')
    if not r['bench_agree']:
        gates.append(f'换基准IC={r.get("ic_alt")}')
    if (r['p_value'] or 1) > spec.p_max:
        gates.append(f'置换p={r["p_value"]}>{spec.p_max}')
    ok_ic = not gates

    ok_mono = r['monotonic'] or (r['mono_rho'] is not None
                                 and abs(r['mono_rho']) >= 0.7)
    if not ok_mono:
        gates.append('档位不单调')

    # 定位分类：择时反转 / 前瞻预测 / 状态同步 分开考核
    ext_thr = _thr(spec.ext_thr, h, _EXT_THR)
    one_thr = _thr(spec.one_thr, h, _ONE_THR)
    ge, gh, gl = r.get('gap_ext'), r.get('gap_hi'), r.get('gap_lo')
    p_ext_ok = r.get('p_extreme') is not None and r['p_extreme'] <= spec.ext_p_max
    if ok_ic and ok_mono:
        role = '前瞻·单调'
    elif (ge is not None and abs(ge) >= ext_thr
          and (r['u_shape'] or r['inv_u']) and p_ext_ok):
        role = '极值反转' if r['u_shape'] else '极值同向'
    elif gh is not None and (abs(gh) >= one_thr or abs(gl) >= one_thr) and p_ext_ok:
        role = '单端门槛'
    elif abs(r['ic_full']) >= spec.weak_ic:
        role = '弱前瞻'
    else:
        role = '状态同步'
    r['role'] = role
    r['failed_gates'] = gates

    if role in ('极值反转', '极值同向', '单端门槛'):
        r['verdict'] = '通过'
    elif ok_ic and ok_mono:
        r['verdict'] = '通过'
    elif ok_ic or role == '弱前瞻':
        r['verdict'] = '弱'
    else:
        r['verdict'] = '不通过'
    return r


def evaluate_timing_signal(indicator, bench_close, bench_alt_close=None,
                           spec: TimingSpec | None = None) -> TimingResult:
    """单指标 × 多前瞻期 体检。

    indicator: pd.Series(date → 指标值)   —— 原始值，函数内部转滚动分位
    bench_close: pd.Series(date → 收盘价) —— 主基准（如万得全A）
    bench_alt_close: 可选备选基准（如沪深300）—— 用于换基准稳健性，None 则跳过该门
    返回 TimingResult（verdict / best_h / role / per_horizon / failed_gates）
    """
    spec = spec or TimingSpec()
    ind = _as_series(indicator).dropna()
    bench = _as_series(bench_close).dropna()
    alt = _as_series(bench_alt_close).dropna() if bench_alt_close is not None else None
    per_horizon = {}
    for h in spec.horizons:
        try:
            per_horizon[h] = _check_horizon(ind, bench, alt, h, spec)
        except Exception as e:                 # 单周期失败不拖垮整体
            per_horizon[h] = {'h': h, 'verdict': f'错误:{e}', 'failed_gates': [str(e)]}
    best = max(spec.horizons,
               key=lambda h: (V_ORDER.get(per_horizon[h].get('verdict'), -1), -h))
    top = per_horizon[best]
    return TimingResult(
        verdict=top.get('verdict'),
        best_h=best,
        role=top.get('role'),
        per_horizon=per_horizon,
        failed_gates=top.get('failed_gates', []),
    )


def evaluate_timing_panel(indicators: dict, bench_close, bench_alt_close=None,
                          spec: TimingSpec | None = None) -> pd.DataFrame:
    """批量体检：{指标名: Series} → 汇总 DataFrame（按 verdict、|IC| 排）。"""
    rows = []
    for name, s in indicators.items():
        r = evaluate_timing_signal(s, bench_close, bench_alt_close, spec)
        top = r.per_horizon.get(r.best_h, {})
        rows.append({'name': name, 'verdict': r.verdict, 'role': r.role,
                     'best_h': r.best_h, 'n': top.get('n'),
                     'ic': top.get('ic_full'), 'sign_share': top.get('roll_sign_share'),
                     'p_value': top.get('p_value'), 'monotonic': top.get('monotonic'),
                     'failed_gates': r.failed_gates})
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df['_v'] = df['verdict'].map(V_ORDER).fillna(-1)
    df['_ic'] = df['ic'].fillna(0).abs()
    return (df.sort_values(['_v', '_ic'], ascending=[False, False])
              .drop(columns=['_v', '_ic']).reset_index(drop=True))
