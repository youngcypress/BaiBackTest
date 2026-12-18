"""strategy_kit 自检：python tests/selfcheck.py 全部 assert 通过即 OK。

纯合成数据，不依赖任何外部数据文件。
"""
import math
import os
import sys
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from strategy_kit import (BacktestSpec, PaperBook, risk_metrics,  # noqa: E402
                          risk_return_table, run_backtest)


def synth() -> pd.DataFrame:
    """30 只股票 × 3 年日价（固定种子，可复现）。"""
    rng = np.random.default_rng(7)
    dates = pd.bdate_range('2022-01-03', '2024-12-31')
    codes = [f'{i:06d}.SZ' for i in range(1, 31)]
    rets = rng.normal(0.0003, 0.015, size=(len(dates), len(codes)))
    return pd.DataFrame(10 * np.cumprod(1 + rets, axis=0),
                        index=dates, columns=codes)


def main():
    close = synth()
    signal = close.pct_change(20)
    res = run_backtest(close, signal,
                       BacktestSpec(rebalance='M', top_n=0.2, cost_bps=0))

    # 1) nav 长度 = 交易日数，且无 NaN
    assert len(res.nav) == len(close), (len(res.nav), len(close))
    assert res.nav.notna().all()

    # 2) picks 每期只数 = ceil(可选数 × top_n)
    for t, ch in res.picks.items():
        valid = int(signal.loc[t].notna().sum())
        assert len(ch) == math.ceil(valid * 0.2), (t, len(ch), valid)

    # 3) cost_bps>0 时 nav 更低
    res_c = run_backtest(close, signal,
                         BacktestSpec(rebalance='M', top_n=0.2, cost_bps=50))
    assert res_c.nav.iloc[-1] < res.nav.iloc[-1]

    # 4) risk_return_table：6 指标 × 2 行 × 5 窗全非空或有限
    #    （卡玛在 maxdd=0 窗口为 None，不得出现 inf——inf 序列化 JSON 会炸前端）
    table = risk_return_table(res.nav,
                              (1 + close.pct_change().mean(axis=1)).cumprod())
    assert len(table['rows']) == 6 and len(table['windows']) == 5
    for row in table['rows']:
        assert len(row['series']) == 2
        for s in row['series']:
            assert len(s['values']) == 5
            assert all(v is None or math.isfinite(v) for v in s['values']), \
                (row['metric'], s['name'], s['values'])
            if row['metric'] != '卡玛比率':
                assert all(v is not None for v in s['values']), \
                    (row['metric'], s['name'], s['values'])

    # 5) maxdd ≤ 0
    assert risk_metrics(res.nav)['maxdd'] <= 0

    # 7) 信号日期=自然月末标签(可能非交易日)时不得丢调仓月（对齐回归，
    #    曾因 2010-01-31 周日标签被 reindex 整行丢掉 68 个月）：
    #    同一月度信号，交易日标签 vs 自然月末标签，调仓次数必须一致
    me_tr = signal.index.to_series().groupby(signal.index.to_period('M')).max()
    sig_m = signal.loc[me_tr.values]                      # 每月最后交易日标签
    sig_c = sig_m.copy()
    sig_c.index = sig_c.index.to_period('M').to_timestamp('M')  # 换自然月末(含周末)
    res_m = run_backtest(close, sig_m, BacktestSpec(rebalance='M', top_n=0.2))
    res_c = run_backtest(close, sig_c, BacktestSpec(rebalance='M', top_n=0.2))
    n_months = close.index.to_period('M').nunique()
    assert len(res_c.picks) == len(res_m.picks), (len(res_c.picks), len(res_m.picks))
    assert len(res_c.picks) >= n_months - 2, (len(res_c.picks), n_months)

    # 6) paper 全流程：total>0 且 ledger 行数>0，且可重新 open
    with tempfile.TemporaryDirectory() as td:
        book = PaperBook.create(td, 'demo', {'cost_bps': 0.0},
                                initial_cash=100_000.0)
        book.set_target('2024-01-02', {'AAA': 0.5, 'BBB': 0.5})
        orders = book.rebalance('2024-01-02', {'AAA': 10.0, 'BBB': 20.0})
        assert len(orders) == 2
        book.mark('2024-01-03', {'AAA': 10.5, 'BBB': 19.0})
        rep = book.report()
        assert rep['total_value'] > 0 and len(book.ledger) > 0
        assert PaperBook.open(td, 'demo').report()['total_value'] > 0

        # 全仓换股 + 双边费用后现金不得为负（WorkBuddy 实测报告的负现金回归）
        book2 = PaperBook.create(td, 'swap', {'cost_bps': 10.0},
                                 initial_cash=100_000.0)
        book2.set_target('2024-01-02', {'AAA': 1.0})
        book2.rebalance('2024-01-02', {'AAA': 10.0, 'BBB': 20.0})
        book2.set_target('2024-01-03', {'BBB': 1.0})
        book2.rebalance('2024-01-03', {'AAA': 10.0, 'BBB': 20.0})
        assert book2.state['cash'] >= 0, book2.state['cash']

    # mining 的 spearman 替代实现（pairwise rank + pearson，不依赖 scipy）与理论值一致
    sa = pd.DataFrame([[1.0, 2, 3], [3, 1, 2]])
    sb = pd.DataFrame([[2.0, 1, 3], [1, 2, 3]])
    rho = (sa.where(sb.notna()).rank(axis=1)
           .corrwith(sb.where(sa.notna()).rank(axis=1), axis=1))
    assert abs(rho.iloc[0] - 0.5) < 1e-12 and abs(rho.iloc[1] + 0.5) < 1e-12, rho

    # 8) factors 流水线：去极值把截面极值拉回、rankpct 落 [0,1]、t1 后移一天
    from strategy_kit import preprocess, standardize, t1_effective, winsorize
    x = pd.DataFrame({'A': [1.0, 1000.0], 'B': [2.0, 3.0], 'C': [3.0, 4.0]},
                     index=pd.to_datetime(['2024-01-02', '2024-01-03']))
    w = winsorize(x, method='mad')
    assert w.loc['2024-01-03', 'A'] < 100, w  # 1000 被 MAD 拉回
    r = standardize(x, 'rankpct')
    assert r.min().min() > 0 and r.max().max() <= 1
    shifted = t1_effective(x)
    assert pd.isna(shifted.iloc[0, 0]) and shifted.iloc[1, 0] == 1.0
    p = preprocess(x, method=None, out='zscore')
    assert np.isfinite(p.values).all()

    # 9) event_study：固定持有单笔收益与手工一致
    from strategy_kit import event_study
    sig = pd.DataFrame([[False, False], [True, False], [False, False],
                        [False, False]],
                       index=close.index[:4], columns=close.columns[:2])
    big = close.iloc[:4, :2].copy()
    big.iloc[3, 0] = big.iloc[2, 0] * 1.10       # 入场(t+1)后第1日+10%
    es = event_study(sig, big, hold=1, step=1)
    assert es['n'] == 1 and abs(es['mean'] - 0.10) < 1e-9, es

    # 10) 展示层自查器：故意错位必须被抓出
    from tests.selfcheck import check_report_table
    demo = ('<table><tr><th>策略</th><th>夏普</th><th>回撤</th></tr>'
            '<tr><td>A</td><td>0.83</td><td>-24.9%</td></tr></table>')
    assert check_report_table(demo, [['A', '0.83', '-24.9%']],
                              ['策略', '夏普', '回撤']) == []
    assert check_report_table(demo, [['A', '-24.9%', '0.83']],
                              ['策略', '夏普', '回撤']) != []

    print('selfcheck OK')


if __name__ == '__main__':
    main()


def check_report_table(html_or_text, expected_rows, expected_cols):
    """展示层自查器：把渲染出的表格与结果 DataFrame 逐格比对。

    用法（在生成报告后调用）：
        check_report_table(html, rows=[['策略A','+10.0%'], ...],
                           expected_cols=['策略', '收益'])
    返回 [(行号, 列名, 实际, 期望)] 的不一致清单；空列表 = 全对。
    经验：展示层 bug（列错位/手写数字过期/符号矛盾）靠人工看极难发现，
    本项目两次事故（夏普回撤对调、KPI与表格不同源）都是它抓出来的。
    """
    import re
    bad = []
    trs = re.findall(r'<tr[^>]*>(.*?)</tr>', html_or_text, re.S)
    cells = []
    for tr in trs:
        vals = [re.sub(r'<[^>]+>', '', v).strip()
                for v in re.findall(r'<t[dh][^>]*>(.*?)</t[dh]>', tr, re.S)]
        if vals:
            cells.append(vals)
    # 与期望逐格比对：只保留首格命中期望首列的行（自然跳过表头行）
    exp = [list(map(str, r)) for r in expected_rows]
    first_cols = {e[0] for e in exp}
    data = [c for c in cells if c and c[0] in first_cols]
    for i, (row, e) in enumerate(zip(data, exp)):
        for j, (a, b) in enumerate(zip(row, e)):
            if a != b:
                bad.append((i, expected_cols[j] if j < len(expected_cols)
                            else f'col{j}', a, b))
    if len(data) != len(exp):
        bad.append((-1, '行数', len(data), len(exp)))
    return bad
