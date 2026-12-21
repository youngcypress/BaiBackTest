"""时序信号体检示例：三类合成指标 → 体检 → 看定位。

直接运行：python examples/timing_demo.py（纯合成数据，零外部依赖）
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from strategy_kit import (TimingSpec, evaluate_timing_panel,  # noqa: E402
                          evaluate_timing_signal)


def main():
    rng = np.random.default_rng(42)
    dates = pd.bdate_range('2017-01-02', '2025-12-31')
    n = len(dates)
    ret = rng.normal(0.0003, 0.012, n)
    bench = pd.Series(100 * np.cumprod(1 + ret), index=dates)
    alt = pd.Series(100 * np.cumprod(1 + ret + rng.normal(0, 0.002, n)), index=dates)

    # ① 强前瞻指标：指标 = 未来 5 日收益 + 噪声 → 应该「通过 / 前瞻·单调 / best_h=5」
    f5 = bench.shift(-5) / bench - 1
    ind_fwd = f5 + rng.normal(0, 0.004, n)

    # ② 纯噪声指标 → 应该「不通过 / 状态同步」
    ind_noise = pd.Series(rng.normal(0, 1, n), index=dates)

    # ③ 极值反转（U 型）：指标绝对值大（两端）→ 未来 20 日收益高，中间低
    #    线性 IC≈0，单调假设会判死；极值检验应该判「极值反转 / 通过」
    rng2 = np.random.default_rng(11)
    ind_ext = pd.Series(rng2.normal(0, 1, n), index=dates)
    rr = np.zeros(n)
    for t in range(n - 20):
        rr[t + 20] = 0.005 * (ind_ext.iloc[t] ** 2 - 1) + rng2.normal(0, 0.01)
    bench2 = pd.Series(100 * np.cumprod(1 + rr), index=dates)
    alt2 = pd.Series(100 * np.cumprod(1 + rr + rng2.normal(0, 0.002, n)), index=dates)

    print('== 单个示例：强前瞻指标 ==')
    r = evaluate_timing_signal(ind_fwd, bench, bench_close_alt := alt)
    print(f'  verdict={r.verdict} best_h={r.best_h} role={r.role}')
    for h in (5, 20):
        d = r.per_horizon[h]
        print(f'  h={h}: IC={d["ic_full"]:+.3f} 滚动同号={d["roll_sign_share"]:.0%} '
              f'置换p={d["p_value"]} 档位单调={d["monotonic"]}')

    print('\n== 极值反转示例（U 型，线性 IC≈0）==')
    re_ = evaluate_timing_signal(ind_ext, bench2, alt2)
    print(f'  verdict={re_.verdict} best_h={re_.best_h} role={re_.role}')
    d = re_.per_horizon[re_.best_h]
    print(f'  h={re_.best_h}: IC={d["ic_full"]:+.3f} 两端-中={d["gap_ext"]:+.4f} '
          f'U型={d["u_shape"]} 极值p={d["p_extreme"]}')
    print(f'  分档收益: {d["bucket_ret"]}')

    print('\n== 批量面板（同基准下对比）==')
    panel = evaluate_timing_panel(
        {'强前瞻': ind_fwd, '纯噪声': ind_noise},
        bench, alt, spec=TimingSpec())
    print(panel[['name', 'verdict', 'role', 'best_h', 'ic', 'p_value']].to_string(index=False))


if __name__ == '__main__':
    main()
