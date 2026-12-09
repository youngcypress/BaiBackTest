# strategy-kit

An ultra-light strategy backtesting + paper-trading framework for China A-share (and fund/ETF) strategies. **Depends only on pandas and numpy** — all data paths are passed in by the caller; the kit contains zero data-source code, zero network calls, and zero hardcoded paths.

## Positioning & scope

**A standardized backtesting foundation for investment advisory (RIA) workflows**, covering the "signal → backtest → metrics → paper trading → publish" pipeline. It optimizes for reproducibility, auditability and easy integration — not for exhaustive strategy expressiveness.

- **In scope today**: daily/weekly/monthly cross-sectional rotation strategies over stocks, ETFs and open-end funds; equal-weight holdings with one-way transaction costs; risk metrics and windowed return tables; a resumable paper-trading ledger.
- **Roadmap**: hedging and derivatives (index-futures overlay, options protection) are planned — advisory use cases are boundaryless, so the foundation grows in stages. High-frequency trading is far future.
- **Out of scope**: no data fetching, no factor library, no LLM/agent code. Those belong to you or your agent.

### Where this sits in the ecosystem

| Project | Layer | Relation |
|---|---|---|
| [microsoft/RD-Agent](https://github.com/microsoft/RD-Agent) | R&D process layer: LLM proposes hypotheses → writes code → backtests → learns (Qlib/Docker bound) | strategy-kit can serve as a Qlib-free backtest executor beneath such agents |
| [TauricResearch/TradingAgents](https://github.com/TauricResearch/TradingAgents) | Research-QA application layer: multi-agent answers (cloud data) | Different layer; no overlap |
| **strategy-kit** | **Execution engine layer**: pure pandas/numpy, no LLM, no data source, no scenario binding | Any agent or script can plug in; the engine just computes |

**Our advantage is being thin.** Most open-source projects ship a heavy shell (framework + data + LLM bundled together). This repo is a clean execution layer you can hand to any agent, any data pipeline.

## Features

- **Daily panel**: pivot a sqlite long table into a date × code wide matrix (adjusted prices), cached per (db, table, columns)
- **Product pools**: stock pool / index constituents (PIT historical snapshots) / ETF pool / fund pool — paths passed in
- **Backtest engine**: D/W/M rebalance, top-N cross-sectional selection, equal-weight buy-and-hold daily NAV, one-way turnover cost
- **Risk metrics**: annualized return/volatility/Sharpe/max-drawdown/Calmar + 5-window return table (1M / 3M / YTD / 1Y / inception)
- **Paper trading ledger**: target weights → fill at close → mark to market → `state.json` + `ledger.parquet` on disk, resumable

## Installation

```bash
pip install -e .            # engine: pandas + numpy only
pip install -e ".[paper]"   # + pyarrow — needed only for PaperBook ledger I/O
# or simply add the strategy_kit/ directory to sys.path
```

## Quickstart

```python
from strategy_kit import (stock_daily, stock_pool, index_members,
                          BacktestSpec, run_backtest,
                          risk_metrics, risk_return_table, PaperBook)

# 1. Data: paths are supplied by you (sqlite / csv / parquet — your choice)
close = stock_daily('data/warehouse.db').load(start='20200101')

# 2. Signal: any date × code scoring frame (here: 20-day momentum; NaN = not selectable)
signal = close.pct_change(20)

# 3. Backtest: monthly rebalance, top 10%, 5 bps one-way cost
spec = BacktestSpec(rebalance='M', top_n=0.1, cost_bps=5)
res = run_backtest(close, signal, spec)
print(res.nav.tail())          # daily NAV
print(res.picks)               # {rebalance_date: [codes...]}
print(risk_metrics(res.nav))   # ann_ret / ann_vol / sharpe / maxdd / calmar

# 4. Risk-return table (5 windows × 6 metrics × strategy/benchmark)
```

See `examples/momentum_demo.py` for a complete runnable example (synthetic data, no files needed).

## Architecture

```
strategy_kit/
├── data.py      DailyPanel: sqlite long table → wide matrix, module-level cache; stock/etf/fund_nav constructors
├── pool.py      stock_pool / index_members(PIT) / etf_pool / fund_pool
├── backtest.py  BacktestSpec → run_backtest → BacktestResult(nav/picks/turnover/n_picks)
├── metrics.py   risk_metrics / window_returns / risk_return_table (annualized ×252)
└── paper.py     PaperBook: create → set_target → rebalance → mark → report
```

Data flow: `data.load()` produces a wide matrix → you compute `signal` (the framework binds no factor logic) → `run_backtest` → `metrics` for tables → `PaperBook` carries the same target weights into simulation.

Conventions:

- NAV: fill at close on rebalance dates; between rebalances each holding buy-and-holds; portfolio = mean of holding curves; NAV = 1 before the first signal
- Turnover: one-way `sum|Δw|/2`, cost `cost_bps × turnover` deducted from NAV on rebalance dates
- Zero hardcoded paths: database, csv, parquet and ledger directories are all parameters

## Data requirements

The engine has **one core contract** and **optional convenience loaders**. You can satisfy the contract with *any* data source — the loaders are just shortcuts.

### Core contract (what `run_backtest` actually consumes)

| Argument | Type | Standard |
|---|---|---|
| `close` | `pd.DataFrame` | index = `DatetimeIndex` of trading dates; columns = security codes; values = **adjusted** close prices (backward or forward adjusted — just be consistent); sorted by date |
| `signal` | `pd.DataFrame` | same index/columns shape as `close`; values = score, **higher = more desirable** (the engine picks the top `top_n`); `NaN` = not selectable that day |
| `benchmark` | `pd.Series` (optional) | index = dates, values = benchmark close; aligned internally with ffill |
| `spec` | `BacktestSpec` | `rebalance` ∈ `'D'|'W'|'M'`, `top_n` int or float(0,1], `cost_bps` float |

Because these are plain DataFrames, you can build them from parquet, CSV, an API client, a data warehouse — anything. The engine never opens a network connection.

### Optional loaders — expected schemas

If you use the built-in loaders, your files must match:

| Loader | Source | Schema |
|---|---|---|
| `stock_daily(db)` | sqlite table `stock_adj_close` | `stockid` TEXT (e.g. `600519.SH`), `trade_date` TEXT `YYYYMMDD`, `value` REAL (adjusted close) |
| `etf_daily(db)` | sqlite table `etf_volume` | `fundid`, `trade_date` `YYYYMMDD`, `adj_close` REAL |
| `fund_nav_daily(db)` | sqlite table `fund_nav` | `fundid`, `trade_date` `YYYYMMDD`, `nav_adj` REAL |
| `stock_pool(csv)` | CSV file | column `stockid` with exchange suffixes `.SZ` / `.SH` / `.BJ` |
| `index_members(parquet, indexid, date)` | parquet | columns `indexid`, `repor_date`, `stockid` — **PIT snapshots**: one row per constituent per disclosure date; the loader takes the latest snapshot with `repor_date <= date` (never look ahead) |
| `etf_pool(db)` | sqlite table `etf_volume` | column `fundid` |
| `fund_pool(db, where)` | sqlite table `fund_info` | classification columns referenced by the `where` clause (e.g. `"投研一级分类='主动权益'"`) |

Robustness notes: `DailyPanel` opens sqlite **read-only**, parses dates as `YYYYMMDD`, and coerces dirty value strings to `NaN` automatically.

### Where data can come from

Any of these (or your own warehouse) works — export/load into the schemas above, or skip the loaders and build DataFrames directly:

| Source | Good for | Notes |
|---|---|---|
| **Wind** | Institutional full coverage (prices, index members, fund NAV) | paid terminal / API |
| **Tushare Pro** | Daily prices, index weights, fund data | token-based, freemium |
| **Akshare** | Free prices/pools scraped from public sites (Eastmoney/Sina/CNINFO) | free, schema needs cleaning |
| **Baostock** | Free historical daily K-lines with adjustment factors | free, A-share only |
| **Eastmoney / Sina / Tencent public endpoints** | DIY quick pulls | rate-limited, fragile |
| **Qlib data dumps** | If you already use Qlib | dump to csv/sqlite yourself, then pivot |
| **Your own ETL / data lake** | Production pipelines | just match the schema |

## Bring your own agent

strategy-kit deliberately contains **no LLM and no strategy logic**. Your agent (or you) produces the `signal` DataFrame; the engine computes deterministically and offline — safe to run inside any agent sandbox.

Typical wiring:

1. **Signal sources**: your factor library output, an ML model's cross-sectional prediction, hand-written rules — or code that an LLM generates at runtime.
2. **Suggested research loop** (the pattern we run internally): *propose a structured hypothesis → implement the signal → backtest → generate feedback against the current best candidate (e.g. annualized-return improvement gates entry) → record the result*; keep failed runs as negative feedback, deduplicate signals that are >0.99 cross-sectionally correlated with existing candidates.
3. **Integration examples**:
   - **Claude Code / any coding agent**: give it this README + your data paths; it writes the signal code and calls `run_backtest` — the whole loop runs in the agent session.
   - **Custom LLM pipeline**: your orchestrator emits a signal function per hypothesis, runs the loop above, and stores candidates in a JSON/CSV ledger.
   - **Full-auto R&D**: [RD-Agent](https://github.com/microsoft/RD-Agent) proposes and implements factors; swap its Qlib executor for this kit if you want a lighter, dependency-free backtest core.

The engine is deterministic: same inputs → same outputs, so agent runs are reproducible and auditable.

## Roadmap

- **Hedging & derivatives**: index-futures hedge overlay, options protection legs (planned — advisory scope is boundaryless)
- Portfolio weight schemes (risk parity etc.), slippage model, multi-instrument joint backtest
- PyPI release, CI (selfcheck is the test suite), type annotations

## Testing

```bash
python tests/selfcheck.py        # 7 assertion groups, synthetic data, no external files
python examples/momentum_demo.py # end-to-end demo: backtest + metrics + paper book
```

## License

MIT — see [LICENSE](LICENSE).

Backtest results are not investment advice.
