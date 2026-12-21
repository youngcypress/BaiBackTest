# 策略挖掘循环 runner（协议 = mining/README.md，借鉴 microsoft/RD-Agent factor loop）
# 用法：python run_round.py rounds/round_N.json
#   假设 JSON → 回测 → 去重/IC → 对比池内 SOTA → 落盘 candidate_pool.json
# 数据路径由 spec.paths 提供（见 rounds/_template.json），本文件零硬编码路径。
import json
import os
import sys
from datetime import date

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))

# RD-Agent bandit reward 权重（见协议 README）：
# ic .1 / icir .1 / rank_ic .05 / rank_icir .05 / arr .25 / ir .15 / -mdd .1 / sharpe .2
W = {'ic': .1, 'icir': .1, 'rank_ic': .05, 'rank_icir': .05,
     'arr': .25, 'ir': .15, 'mdd': .1, 'sharpe': .2}

REQUIRED = ('round', 'hypothesis', 'signal', 'rebalance', 'top_n', 'cost_bps', 'start')
POOL = os.environ.get('MINING_POOL', os.path.join(HERE, 'candidate_pool.json'))

sys.path.insert(0, os.path.dirname(HERE))
from strategy_kit import (BacktestSpec, risk_metrics, run_backtest,  # noqa: E402
                          sharpe_significance, stock_daily, stock_pool)


def load_spec(path: str) -> dict:
    with open(path, encoding='utf-8') as f:
        spec = json.load(f)
    missing = [k for k in REQUIRED if k not in spec]
    assert not missing, f'spec missing fields: {missing}'
    # 假设三源强制：literature 至少一条（论文/研报URL、ledger:<因子名>、
    # theory:<代表人物/理论>）——防退化成纯参数调优（2026-12-17 协议升级）
    lit = spec.get('literature') or []
    assert lit, ('spec.literature required: >=1 of paper/report URL | '
                 'ledger:<factor> | theory:<name> —— 假设必须有外部证据源')
    paths = spec.get('paths') or {}
    missing = [k for k in ('pool_csv', 'bench_csv') if k not in paths]
    if 'close_db' not in paths and 'close_csv' not in paths:
        missing.append('close_db|close_csv')
    assert not missing, f'spec.paths missing: {missing}'
    return spec


def load_data(spec: dict):
    """paths.close_db(或 close_csv) / pool_csv / bench_csv → close(池内), bench。"""
    p = spec['paths']
    if p.get('close_csv'):   # csv 宽表：index=trade_date YYYYMMDD, columns=代码
        close = pd.read_csv(p['close_csv'], index_col=0, low_memory=False)
        close.index = pd.to_datetime(close.index.astype(str), format='%Y%m%d')
        close = close.sort_index()
    else:
        close = stock_daily(p['close_db']).load(start='20090601')
    codes = set(stock_pool(p['pool_csv']))
    close = close[[c for c in close.columns if c in codes]]
    usecols = ['date', spec.get('bench_col', '000985.CSI')]
    bench = pd.read_csv(p['bench_csv'], usecols=usecols,
                        parse_dates=['date']).set_index('date')[usecols[1]]
    return close, bench


def load_factors(spec: dict) -> dict:
    """spec.factors = {别名: 源} → {别名: date×code 宽表}。
    源 = 因子名（优先读 paths.factors_cache/<名>.parquet，回退 paths.factors_pkl），
    或以 .csv 结尾的宽表路径（含 trade_date 列 YYYYMMDD）。"""
    keys = spec.get('factors') or {}
    if not keys:
        return {}
    p = spec.get('paths') or {}
    cache_dir = p.get('factors_cache')
    pkl_path = p.get('factors_pkl')
    store = None
    out = {}
    for alias, name in keys.items():
        if name.endswith('.csv'):
            raw = pd.read_csv(name, low_memory=False)
            raw.index = pd.to_datetime(raw.pop('trade_date'), format='%Y%m%d')
            raw = raw.apply(pd.to_numeric, errors='coerce')  # dirty strings -> NaN
        else:
            cp = os.path.join(cache_dir, f'{name}.parquet') if cache_dir else None
            if cp and os.path.exists(cp):
                raw = pd.read_parquet(cp)
            else:
                assert pkl_path, f'factor {name}: no factors_cache/factors_pkl in paths'
                if store is None:
                    store = pd.read_pickle(pkl_path)['single_factors']
                raw = store[name]['raw_factor'].copy()
            raw.index = pd.to_datetime(raw.index, format='%Y%m%d')
        out[alias] = raw
    return out


def main(spec_path: str):
    spec = load_spec(spec_path)
    close, bench = load_data(spec)
    ns = {'close': close, 'pd': pd, 'np': np, **load_factors(spec)}
    signal = eval(spec['signal'], ns)  # ponytail: hypothesis file's own formula
    assert isinstance(signal, pd.DataFrame), 'signal must be date×code DataFrame'

    pool = {'sota': None, 'entries': []}
    if os.path.exists(POOL):
        pool = json.load(open(POOL, encoding='utf-8'))

    # Dedup guard: |spearman| vs every historical pool signal > 0.99 -> reject.
    # Each historical signal loads ITS OWN spec.factors (same alias may differ).
    for e in pool['entries']:
        s0 = e['spec'].get('signal')
        if not s0:
            continue
        ns0 = {'close': close, 'pd': pd, 'np': np, **load_factors(e['spec'])}
        sig0 = eval(s0, ns0)
        # pairwise-complete rank + pearson = spearman，不依赖 scipy（保持 pandas/numpy only）
        rho = float(signal.where(sig0.notna()).rank(axis=1)
                    .corrwith(sig0.where(signal.notna()).rank(axis=1), axis=1).abs().mean())
        # 可选集 Jaccard：门槛/掩码变化是实质变化（同一公式在不同可选集上
        # 是不同策略），仅当"信号值高度相关 且 可选集几乎相同"才判重复
        m1, m2 = signal.notna(), sig0.notna()
        jac = float((m1 & m2).sum().sum()) / max(float((m1 | m2).sum().sum()), 1.0)
        assert not (rho > 0.99 and jac >= 0.99), (
            f'dedup rejected: |spearman|={rho:.3f}>0.99 & jaccard={jac:.3f}>=0.99 '
            f'vs round {e["round"]}')

    # IC vs forward 20d return (pearson=ic, spearman=rank_ic), daily mean
    warmup = int(spec.get('warmup', 80))
    fwd = close.pct_change(20).shift(-20)
    ic_s = (signal.where(fwd.notna()).rank(axis=1)
            .corrwith(fwd.where(signal.notna()).rank(axis=1), axis=1).dropna().iloc[warmup:])
    ic_p = signal.corrwith(fwd, axis=1, method='pearson').dropna().iloc[warmup:]
    metrics = {
        'ic': float(ic_p.mean()), 'icir': float(ic_p.mean() / ic_p.std()),
        'rank_ic': float(ic_s.mean()), 'rank_icir': float(ic_s.mean() / ic_s.std()),
    }

    bt_spec = BacktestSpec(rebalance=spec['rebalance'], top_n=spec['top_n'],
                           cost_bps=spec['cost_bps'],
                           exposure=spec.get('exposure', 1.0))
    try:
        res = run_backtest(close, signal, bt_spec, benchmark=bench, start=spec['start'])
        m = risk_metrics(res.nav)
        metrics['arr'] = m['ann_ret']
        metrics['sharpe'] = m['sharpe']
        metrics['mdd'] = m['maxdd']
        b = bench.reindex(res.nav.index).ffill()
        ex = res.nav.pct_change().dropna() - b.pct_change().dropna()
        metrics['ir'] = float(ex.mean() / ex.std() * np.sqrt(252)) if ex.std() > 0 else 0.0
        # 多重检验校正：池内已有 N 轮 = N 次试验，挑最优必然虚高（LEAN DSR 借鉴）
        # 只用池里已记录的夏普（不含本轮）→ 事前基准，避免用本轮结果给自己定基准
        # 池里存的是年化夏普，DSR 的 V 要求日频 → 先 ÷ sqrt(252)
        prev_sh = [e['metrics']['sharpe'] / np.sqrt(252) for e in pool['entries']
                   if e.get('metrics', {}).get('sharpe') is not None]
        sig = sharpe_significance(res.nav, n_trials=len(prev_sh) + 1,
                                  trial_sharpes=prev_sh or None)
        metrics['psr'] = sig['psr']
        metrics['dsr'] = sig['dsr']
        metrics['sr0_ann'] = sig['sr0_ann']
        obs = (f'backtest {res.nav.index[0]:%Y%m%d}~{res.nav.index[-1]:%Y%m%d}, '
               f'{len(res.picks)} rebalances, final nav {res.nav.iloc[-1]:.3f}'
               + (f', dsr {sig["dsr"]:.3f} (N={sig["n_trials"]})'
                  if sig['dsr'] is not None else ''))
    except Exception as exc:  # protocol: failures also recorded, never dropped
        entry = {'round': spec['round'], 'date': str(date.today()), 'spec': spec,
                 'metrics': {}, 'feedback': {
                     'observations': f'backtest failed: {type(exc).__name__}: {exc}',
                     'evaluation': 'failed round, not competing for SOTA',
                     'new_hypothesis': spec.get('next_hypothesis'),
                     'decision': False, 'acceptable': False}}
        pool['entries'].append(entry)
        json.dump(pool, open(POOL, 'w', encoding='utf-8'),
                  ensure_ascii=False, indent=1)
        raise

    metrics['composite'] = float(W['ic'] * metrics['ic'] + W['icir'] * metrics['icir']
                                 + W['rank_ic'] * metrics['rank_ic']
                                 + W['rank_icir'] * metrics['rank_icir']
                                 + W['arr'] * metrics['arr'] + W['ir'] * metrics['ir']
                                 + W['mdd'] * (-metrics['mdd'])
                                 + W['sharpe'] * metrics['sharpe'])

    sota = pool['sota']
    if sota is None:
        decision, eval_text = True, 'empty pool, initial SOTA'
    else:
        decision = metrics['arr'] > sota['metrics']['arr']  # protocol: higher CAGR wins
        eval_text = (f"vs SOTA(round {sota['round']}): arr {metrics['arr']:.4f} vs "
                     f"{sota['metrics']['arr']:.4f} -> {'replace' if decision else 'keep'}")
    # DSR 不否决入池（协议仍看 arr），但 DSR<0.5 = 可能是挑出来的运气，须在报告里写明
    if metrics.get('dsr') is not None and metrics['dsr'] < 0.5:
        eval_text += f" | WARN: dsr={metrics['dsr']:.3f}<0.5, 多轮挑选下不显著"
    entry = {
        'round': spec['round'], 'date': str(date.today()),
        'spec': spec,
        'metrics': {k: (round(v, 6) if isinstance(v, (int, float)) else v)
                    for k, v in metrics.items()},
        'feedback': {'observations': obs, 'evaluation': eval_text,
                     'new_hypothesis': spec.get('next_hypothesis'),
                     'decision': decision, 'acceptable': bool(decision)},
    }
    pool['entries'].append(entry)
    if decision:
        pool['sota'] = entry
    json.dump(pool, open(POOL, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)

    print(json.dumps({'decision': decision, 'evaluation': eval_text,
                      'metrics': entry['metrics'], 'obs': obs},
                     ensure_ascii=False, indent=1))
    assert len(res.nav) > 1000 and os.path.exists(POOL), 'backtest or pool write failed'


if __name__ == '__main__':
    assert len(sys.argv) == 2, 'usage: python run_round.py rounds/round_N.json'
    main(sys.argv[1])
