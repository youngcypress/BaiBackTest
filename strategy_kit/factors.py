"""因子预处理通用流水线：去极值 → 标准化 → 中性化 → 分位。

沉淀自本项目因子研究的经验（分类参考见 README《因子处理参考》）：
- 截面处理按行(=当日截面)计算，禁止全样本混算
- 打分/合成用截面百分位 rankpct，回归/IC 用 z-score
- 中性化 = 逐日 OLS 残差（行业哑变量 + 对数市值）
- 估值类用自身历史分位，其余因子用横截面分位——两套口径不可混用
- 财报/分红类因子先 T+1 生效对齐（t1_effective），再进流水线
"""
import numpy as np
import pandas as pd


def winsorize(df, method='mad', n=3):
    """截面去极值。'mad'=中位数绝对偏差(稳健,默认)；'sigma'=均值标准差。

    经验：财务增速类长尾极重(净利增速可到5000%)，MAD 比 3σ 稳，
    两者都保留；roe_ttm 等特殊分布可在调用前单独处理。
    """
    if method == 'mad':
        med = df.median(axis=1)
        mad = df.sub(med, axis=0).abs().median(axis=1)
        lo, hi = med - n * 1.4826 * mad, med + n * 1.4826 * mad
    elif method == 'sigma':
        mu, sd = df.mean(axis=1), df.std(axis=1)
        lo, hi = mu - n * sd, mu + n * sd
    else:
        raise ValueError(f'unknown method: {method}')
    return df.clip(lower=lo, upper=hi, axis=0)


def standardize(df, method='zscore'):
    """截面标准化。'zscore'(IC/回归) 或 'rankpct'(0-1 打分,并列取平均)。

    经验：PB/ROE 类因子合成前必须整列 rank——分组内 rank 会引入组间不可比。
    """
    if method == 'zscore':
        return df.sub(df.mean(axis=1), axis=0).div(df.std(axis=1), axis=0)
    if method == 'rankpct':
        return df.rank(axis=1, pct=True)
    raise ValueError(f'unknown method: {method}')


def neutralize(factor, industry, log_mkv=None):
    """OLS 截面中性化：factor ~ 行业哑变量 + 对数市值，取残差（逐日截面）。

    factor/date×code；industry=同形行业名宽表；log_mkv=同形对数市值(None=只行业中性)。
    截面 <10 只有效样本当日跳过（保留 NaN）。返回残差原值（未标准化）。
    """
    out = factor.copy().astype(float)
    inds = industry.reindex_like(factor)
    for dt in factor.index:
        y = factor.loc[dt]
        mask = y.notna() & inds.loc[dt].notna()
        if mask.sum() < 10:
            continue
        X = pd.get_dummies(inds.loc[dt][mask].astype(str), drop_first=True).astype(float)
        y2 = y[mask]
        if log_mkv is not None:
            x = log_mkv.loc[dt][mask]
            keep = x.notna()
            y2, X2 = y2[keep], X[keep]
            X2 = X2.assign(lmv=x[keep])
        else:
            X2 = X
        if len(y2) < 10 or X2.shape[1] < 1:
            continue
        beta, *_ = np.linalg.lstsq(X2.values, y2.values, rcond=None)
        out.loc[dt, y2.index] = y2.values - X2.values @ beta
    return out


def ts_percentile(series, window=1260, min_periods=5):
    """自身历史分位（估值类专用）：当前值在自身过去 window 期中的百分位(0-1)。

    经验：有效点 < min_periods 记 0.5（中性），PE 为负的样本调用前先
    换 PB 或置 0.5，勿让负 PE 参与排序。
    """
    return series.rolling(window, min_periods=min_periods).rank(pct=True)


def t1_effective(wide):
    """date×code 因子宽表 T+1 生效：整体后移一个交易日（前提=已日频 ffill）。

    财报/分红类因子在公告日当天可见即属前视，实测 1D IC 虚高可达清零级；
    shift(1) 后任何一天用的都是"前一交易日已公告"的值。价格量价类因子
    （当日收盘计算、次日使用）不需要此步——由回测引擎的信号对齐保证。
    """
    return wide.shift(1)


def preprocess(factor, industry=None, log_mkv=None, method='siz_ind',
               out='rankpct', winsor='mad'):
    """一站式：去极值 → z-score → (可选)中性化 → 输出口径。

    method: None(只去极值+标准化) / 'ind' / 'size' / 'siz_ind'
    out: 'rankpct'(打分,0-1) / 'zscore'(IC) / 'raw'(残差原值)
    """
    f = winsorize(factor.astype(float), method=winsor)
    if method is None:
        pass
    elif method in ('ind', 'size', 'siz_ind'):
        f = standardize(f, 'zscore')
        f = neutralize(f, industry,
                       log_mkv=log_mkv if method in ('size', 'siz_ind') else None)
    else:
        raise ValueError(f'unknown method: {method}')
    if out == 'rankpct':
        return standardize(f, 'rankpct')
    if out == 'zscore':
        return standardize(f, 'zscore')
    if out == 'raw':
        return f
    raise ValueError(f'unknown out: {out}')
