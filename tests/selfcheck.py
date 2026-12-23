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

    # 3b) 仓位 exposure：0=全程现金(nav 恒 1)、0.5 收益介于空仓与满仓之间、
    #     Series 仓位与等值 float 一致、降仓计入换手（现金也算持仓）
    res_0 = run_backtest(close, signal,
                         BacktestSpec(rebalance='M', top_n=0.2, exposure=0.0))
    assert abs(res_0.nav.iloc[-1] - 1.0) < 1e-12, res_0.nav.iloc[-1]
    res_h = run_backtest(close, signal,
                         BacktestSpec(rebalance='M', top_n=0.2, exposure=0.5))
    lo, hi = sorted([res_0.nav.iloc[-1], res.nav.iloc[-1]])
    assert lo < res_h.nav.iloc[-1] < hi, (res_0.nav.iloc[-1], res_h.nav.iloc[-1])
    exp_series = pd.Series(0.5, index=close.index)
    res_s = run_backtest(close, signal,
                         BacktestSpec(rebalance='M', top_n=0.2, exposure=exp_series))
    assert abs(res_s.nav.iloc[-1] - res_h.nav.iloc[-1]) < 1e-12
    assert (res_s.exposure == 0.5).all()
    # 降仓计入换手：只买同一只股票(股内换手=0)，仓位 1→0.5 当次换手 = 0.5
    one = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    one.iloc[:, 0] = 1.0
    exp_step = pd.Series(1.0, index=close.index)
    exp_step.iloc[len(close) // 2:] = 0.5
    step = run_backtest(close, one, BacktestSpec(
        rebalance='M', top_n=1, exposure=exp_step))
    chg = step.turnover[step.turnover > 1e-12]
    assert len(chg) == 2, step.turnover.head(5)      # 首仓 0.5 + 降仓 0.5
    assert abs(chg.iloc[1] - 0.5) < 1e-12, chg

    # 3d) T+1 成交：信号日 t 选股、t+1 收盘成交——t→t+1 的涨幅不能吃到
    #     （同收盘成交会吃到，收益翻倍；旧实现此处 final=4.0）
    two = pd.DataFrame({'A': [1.0, 2.0, 4.0, 4.0], 'B': [1.0, 1.0, 1.0, 1.0]},
                       index=pd.bdate_range('2023-01-02', periods=4))
    sig = pd.DataFrame({'A': 1.0, 'B': 0.0}, index=two.index)
    r_t1 = run_backtest(two, sig, BacktestSpec(rebalance='D', top_n=1))
    assert abs(r_t1.nav.iloc[-1] - 2.0) < 1e-12, r_t1.nav.tolist()

    # 3e) 成本按证券成交名义双边各收（单边费率）：首仓 1 条腿、全换仓 2 条腿
    sig2 = pd.DataFrame({'A': [1.0, 0.0, 0.0, 0.0], 'B': [0.0, 1.0, 1.0, 1.0]},
                        index=two.index)
    flat = pd.DataFrame(1.0, index=two.index, columns=['A', 'B'])
    r_c = run_backtest(flat, sig2, BacktestSpec(rebalance='D', top_n=1, cost_bps=100))
    # d1 首仓买 1.0 名义 → 扣 1% = 0.99；d2 全换仓卖 1.0 + 买 0.99 → 扣 (1+.99)×1% → 0.9701
    assert abs(r_c.nav.iloc[1] - 0.99) < 1e-12, r_c.nav.tolist()
    assert abs(r_c.nav.iloc[2] - 0.9701) < 1e-12, r_c.nav.tolist()

    # 3f) 跌停顺延卖出：T 日调仓要卖但跌停 → 卖不出；次日打开后按次日价卖
    #     A: 10,10,10,8,6（d3 跌停 d4 续跌）；B: 恒 10；d0/d1 选 A，d2 起选 B
    px_f = pd.DataFrame({'A': [10.0, 10.0, 10.0, 8.0, 6.0],
                         'B': [10.0] * 5}, index=pd.bdate_range('2023-01-02', periods=5))
    sig_ab = pd.DataFrame({'A': [1.0, 1.0, 0.0, 0.0, 0.0],
                           'B': [0.0, 0.0, 1.0, 1.0, 1.0]}, index=px_f.index)
    spec_d = BacktestSpec(rebalance='D', top_n=1, cost_bps=0)
    r_ok = run_backtest(px_f, sig_ab, spec_d)        # 无涨跌停：d3 按 8 卖出 A
    assert abs(r_ok.nav.iloc[-1] - 0.8) < 1e-12, r_ok.nav.tolist()
    cs = pd.DataFrame(True, index=px_f.index, columns=px_f.columns)
    cs.loc[px_f.index[3], 'A'] = False               # d3 A 跌停不可卖
    r_lim = run_backtest(px_f, sig_ab, spec_d, can_sell=cs)
    assert abs(r_lim.nav.iloc[3] - 0.8) < 1e-12, r_lim.nav.tolist()   # d3 卖不出，仍持 A
    assert abs(r_lim.nav.iloc[-1] - 0.6) < 1e-12, r_lim.nav.tolist()  # d4 打开按 6 卖出

    # 3g) 涨停顺延买入：d2 要买 B 但涨停 → 买不进；d3 打开后按 d3 价买（现金约束部分成交）
    #     B: 10,10,12,13,13 → 无限制 13/12=1.0833；顺延到 d3 只能按 13 买 1 元 → 1.0
    px_u = pd.DataFrame({'A': [10.0] * 5,
                         'B': [10.0, 10.0, 12.0, 13.0, 13.0]},
                        index=pd.bdate_range('2023-01-02', periods=5))
    sig_ab2 = pd.DataFrame({'A': [1.0, 0.0, 0.0, 0.0, 0.0],
                            'B': [0.0, 1.0, 1.0, 1.0, 1.0]}, index=px_u.index)
    r_u0 = run_backtest(px_u, sig_ab2, spec_d)
    assert abs(r_u0.nav.iloc[-1] - 13.0 / 12.0) < 1e-12, r_u0.nav.tolist()
    cb = pd.DataFrame(True, index=px_u.index, columns=px_u.columns)
    cb.loc[px_u.index[2], 'B'] = False               # d2 B 涨停不可买
    r_u1 = run_backtest(px_u, sig_ab2, spec_d, can_buy=cb)
    assert abs(r_u1.nav.iloc[-1] - 1.0) < 1e-12, r_u1.nav.tolist()

    # 3c) sharpe_significance：单调上涨净值 PSR→1；纯噪声高试次数 DSR < PSR
    from strategy_kit import sharpe_significance
    up = pd.Series(np.linspace(1, 2, 500))
    su = sharpe_significance(up)
    assert su['psr'] > 0.999, su
    rng0 = np.random.default_rng(3)
    noise = pd.Series(np.cumprod(1 + rng0.normal(0, 0.01, 1000)))
    s1 = sharpe_significance(noise, n_trials=1)
    s20 = sharpe_significance(noise, n_trials=20)
    assert s1['psr'] is not None and s20['dsr'] <= s1['psr'] + 1e-12
    assert abs(s20['sr0_ann'] - 0.0) > 0, s20   # 试验次数>1 时基准夏普被上调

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

    # 11) timing 时序体检：强前瞻指标 → 通过/前瞻·单调；纯噪声 → 不通过
    from strategy_kit import TimingSpec, evaluate_timing_panel, evaluate_timing_signal
    rng = np.random.default_rng(42)
    dates = pd.bdate_range('2017-01-02', '2025-12-31')
    n = len(dates)
    ret = rng.normal(0.0003, 0.012, n)
    bench = pd.Series(100 * np.cumprod(1 + ret), index=dates)
    alt = pd.Series(100 * np.cumprod(1 + ret + rng.normal(0, 0.002, n)), index=dates)
    f5 = bench.shift(-5) / bench - 1
    ind_good = f5 + rng.normal(0, 0.004, n)
    ind_noise = pd.Series(rng.normal(0, 1, n), index=dates)

    rg = evaluate_timing_signal(ind_good, bench, alt)
    assert rg.verdict == '通过' and rg.best_h == 5 and rg.role == '前瞻·单调', rg
    assert rg.per_horizon[5]['ic_full'] > 0.5

    rn = evaluate_timing_signal(ind_noise, bench, alt)
    assert rn.verdict != '通过', rn.verdict
    assert rn.per_horizon[5]['role'] == '状态同步'

    # 12) timing 非线性：U 型极值（两端高中间低）→ 极值反转，即使线性 IC≈0
    rng2 = np.random.default_rng(11)
    ind_ext = pd.Series(rng2.normal(0, 1, n), index=dates)
    rr = np.zeros(n)
    for t in range(n - 20):
        rr[t + 20] = 0.005 * (ind_ext.iloc[t] ** 2 - 1) + rng2.normal(0, 0.01)
    bench2 = pd.Series(100 * np.cumprod(1 + rr), index=dates)
    alt2 = pd.Series(100 * np.cumprod(1 + rr + rng2.normal(0, 0.002, n)), index=dates)
    re_ = evaluate_timing_signal(ind_ext, bench2, alt2)
    assert re_.verdict == '通过' and re_.role == '极值反转' and re_.best_h == 20, re_
    d20 = re_.per_horizon[20]
    assert d20['u_shape'] and d20['p_extreme'] <= 0.05, d20

    # 13) timing 批量面板：排序与字段
    panel = evaluate_timing_panel({'good': ind_good, 'noise': ind_noise}, bench, alt)
    assert list(panel.columns)[:4] == ['name', 'verdict', 'role', 'best_h']
    assert panel.iloc[0]['name'] == 'good' and panel.iloc[0]['verdict'] == '通过'

    # 14) W 调仓跨年周不乱序（2010-01-01 属 ISO 2009-W53，曾因用自然年拼周号倒序）
    idx_w = pd.bdate_range('2009-12-28', '2010-01-18')  # 多给一天：末日信号无 T+1 成交日
    px_w = pd.DataFrame(1.0, index=idx_w, columns=['A'])
    res_w = run_backtest(px_w, px_w * 1.0, BacktestSpec(rebalance='W', top_n=1))
    reb_w = list(res_w.picks)
    assert reb_w == sorted(reb_w) and len(reb_w) == 3, reb_w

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
