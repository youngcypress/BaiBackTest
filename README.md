# strategy-kit

超轻量 A 股（及基金/ETF）策略回测 + 实盘模拟框架。**只依赖 pandas 和 numpy**——所有数据路径由调用方传入，框架内零数据源代码、零网络请求、零硬编码路径。

## 定位与边界

**面向投顾（RIA）工作流的标准化回测底座**，覆盖"信号 → 回测 → 指标 → 模拟盘 → 发布"全链路，为可复现、可审计、易集成而优化——不为穷尽策略表达力而优化。

- **当前范围**：股票/ETF/场外基金的日/周/月频横截面轮动；等权持仓 + 单边交易成本；风险指标与分窗口收益表；可断点续跑的模拟盘账本。
- **路线图**：对冲与衍生品（股指期货对冲叠加、期权保护腿）——投顾场景无边界，底座分阶段生长；高频交易远期。
- **明确不做**：不拉数据、不含因子库、不含 LLM/agent 代码——这些属于你或你的 agent。

### 在生态中的位置

| 项目 | 层级 | 关系 |
|---|---|---|
| [microsoft/RD-Agent](https://github.com/microsoft/RD-Agent) | 研发流程层：LLM 提假设 → 写代码 → 回测 → 学习（绑定 Qlib/Docker） | strategy-kit 可作为其下方免 Qlib 的回测执行器 |
| [TauricResearch/TradingAgents](https://github.com/TauricResearch/TradingAgents) | 研究问答应用层：多智能体问答（云端数据） | 不同层级，无重叠 |
| **strategy-kit** | **执行引擎层**：纯 pandas/numpy，无 LLM、无数据源、无场景绑定 | 任何 agent 或脚本即插即用，引擎只负责计算 |

**我们的优势就是薄。** 多数开源项目外壳沉重（框架+数据+LLM 打包）。本仓库是一层干净的执行层，可以交给任何 agent、任何数据流水线。

## 核心回测引擎的组成部分

`run_backtest(close, signal, spec)` 内部是一条五步流水线，全部确定性、可审计：

```
输入: close (date×code 复权价) + signal (date×code 打分, NaN=不可选)
  │
  ├─ ① 信号对齐      自然月末标签(可能非交易日)对齐到 ≤ 该日的最后交易日，
  │                   再日频 ffill 持续有效到下次更新（防前视、防丢月）
  ├─ ② 调仓日历      按 spec.rebalance 生成候选调仓日：
  │                   D=每个交易日 / W=每周最后交易日 / M=每月最后交易日
  ├─ ③ 截面选股      调仓日取 signal 非 NaN 截面降序 top_n（int=固定只数，
  │                   float=比例 ceil 取整），等权分配，累计单边换手 Σ|Δw|/2
  ├─ ④ 净值合成      调仓间每股 buy-and-hold，组合=持仓内增长曲线均值；
  │                   调仓日扣成本 cost_bps × 换手；首个信号前 nav=1（空仓）
  └─ ⑤ 基准对齐      (可选) benchmark 日净值/日收益判定后归一、ffill 对齐策略日历
  │
输出: BacktestResult { nav, dates, picks, turnover, n_picks, benchmark }
```

引擎之外的三个配套模块：

| 模块 | 职责 |
|---|---|
| `metrics.py` | `risk_metrics`（全样本 5 指标）/ `window_returns`（5 窗口收益）/ `risk_return_table`（5 窗 × 6 指标 × 策略/基准） |
| `paper.py` | `PaperBook`：目标权重 → 收盘价成交（整股、先卖后买、现金不为负）→ 盯市 → `state.json` + `ledger.parquet` 落盘，可 `open` 续跑 |
| `data.py` / `pool.py` | 可选便捷加载器：sqlite 长表转宽表、股票池/指数成分(PIT)/ETF 池/基金池——路径全由调用方传入 |

## 关键口径与执行假设

阅读回测结果前请先读这一节，全部口径集中在此：

- **净值**：调仓日收盘成交；调仓间每股 buy-and-hold；组合 = 持仓内增长曲线均值；首个信号前 nav=1。
- **成本**：`cost_bps × 单边换手`，在调仓日从净值扣除；首仓换手从 0 起算记 0.5（`Σ|Δw|/2` 惯例）。
- **夏普**：**CAGR / 年化波动（rf=0）**，非常规的 `日均收益×252/波动` 口径；短窗口下两者可差数倍，对外报告请注明口径。
- **卡玛**：`CAGR / |最大回撤|`；窗口内无回撤（maxdd=0）时返回 `None`（不返回 inf，避免 JSON 序列化炸前端）。
- **年化**：统一 `periods_per_year=252`。
- **执行假设（未建模）**：按调仓日收盘价全额成交；**不模拟涨跌停无法成交、停牌、T+1、一字板、滑点、卖出印花税**。回测结果≠实盘可复现，勿直接用于实盘决策。
- **基准口径陷阱**：等权基准必须用收益净值 `(1 + close.pct_change().mean(axis=1)).cumprod()`；`close.mean(axis=1)` 是价格均值（高价股主导、不复利），不是组合净值，足以颠覆超额收益结论。
- **复权口径**：`close` 建议用**后复权价**——前复权以最新价为锚，每次分红改写整条历史（不可复现），且除权日附近会产超涨跌停的虚假跳变污染动量信号。

## 特性

- **日频面板**：sqlite 长表 pivot 成 date×code 宽表（复权价），按 (db, table, columns) 模块级缓存
- **产品池**：股票池 / 指数成分（PIT 历史快照）/ ETF 池 / 基金池——路径传入
- **回测引擎**：D/W/M 调仓、top-N 横截面选股、等权 buy-and-hold 日频净值、单边换手成本
- **风险指标**：年化收益/波动/夏普/最大回撤/卡玛 + 5 窗口收益表（近1月/近3月/今年以来/近1年/成立以来）
- **模拟盘账本**：目标权重 → 收盘成交 → 盯市 → 落盘，可断点续跑
- **文献检索**：`mining/lit_search.py` 免费论文（arXiv/OpenAlex）/ 研报（东财）/ 公众号（搜狗+直读），纯标准库，喂假设生成

## 安装

```bash
pip install -e .            # 引擎本体：仅 pandas + numpy
pip install -e ".[paper]"   # + pyarrow —— 仅 PaperBook 账本读写需要
# 或者直接把 strategy_kit/ 目录加进 sys.path
```

> 账本 parquet 引擎 pyarrow / fastparquet 二选一即可；若镜像源缺 pyarrow wheel（如 Python 3.13 早期），`pip install fastparquet` 同样能跑通。

## 快速开始

```python
from strategy_kit import (stock_daily, stock_pool, index_members,
                          BacktestSpec, run_backtest,
                          risk_metrics, risk_return_table, PaperBook)

# 1. 数据：路径由你提供（sqlite / csv / parquet 随意）
close = stock_daily('data/warehouse.db').load(start='20200101')

# 2. 信号：任意 date×code 打分面板（此处：20 日动量；NaN = 不可选）
signal = close.pct_change(20)

# 3. 回测：月调仓、前 10%、单边 5bps 成本
spec = BacktestSpec(rebalance='M', top_n=0.1, cost_bps=5)
res = run_backtest(close, signal, spec)
print(res.nav.tail())          # 日频净值
print(res.picks)               # {调仓日: [代码,...]}
print(risk_metrics(res.nav))   # ann_ret / ann_vol / sharpe / maxdd / calmar

# 4. 分窗口风险收益表（5 窗 × 6 指标 × 策略/基准）
#    等权基准务必用收益净值口径：
bench = (1 + close.pct_change().mean(axis=1)).cumprod()
print(risk_return_table(res.nav, bench))
```

完整可运行示例见 `examples/momentum_demo.py`（纯合成数据，无需任何文件）。

## 案例

### 案例 1：动量轮动回测（回测引擎端到端）

`python examples/momentum_demo.py`——合成数据、固定种子、可复现：20 日动量信号、月调仓、前 10%、单边 5bps 成本。结果：**年化 9.4% / 波动 10.1% / 夏普 0.94 / 最大回撤 −17.7% / 卡玛 0.53**，36 次调仓；同一套目标权重顺进 `PaperBook` 模拟盘（成交 6 笔、单笔换手 0.74%、账本 12 行落盘）。读数前先看上文《关键口径与执行假设》——夏普是 CAGR/vol 口径，等权基准必须用收益净值。

### 案例 2：AI 挖掘循环跑一轮（假设 → 回测 → 反馈）

`mining/` 目录把"提出假设 → 实现 → 回测 → 反馈 → 落盘"五步固化成可审计协议（详见 [mining/README.md](mining/README.md)）：

1. **Propose**：复制 `mining/rounds/_template.json`，写入结构化假设（如"60 日低波动，月调仓，避开池内高相关信号"）+ `spec.paths` 数据路径；
2. **Implement**：按信号纪律写 `signal`（date×code 打分，只用 ≤ 调仓日已公开信息）；
3. **Run**：`python mining/run_round.py rounds/round_1.json`——IC、回测、composite 评分、池内去重断言一条命令跑完；
4. **Feedback**：与池内 SOTA 对比，**年化提升即入池**，失败也记一条负反馈（不静默丢轮）；
5. **Record**：自动追加 `candidate_pool.json`（只增不删）。

参考战绩（10 轮、预算 12、连续 2 负即停）：SOTA 年化 **14.0% → 17.1%（+3.1pp，全部来自单变量受控对照）**，沉淀 3 条口径级知识。**入池 ≠ 上线**：发布前须完整研究报告 + 人工审批。

### 案例 3：文献检索喂假设（lit_search）

挖掘循环 Propose 前的免费调研，纯标准库、零第三方依赖，三个免费源 + 文章直读：

```bash
python mining/lit_search.py papers "limit up momentum China A-share" -n 3  # arXiv(q-fin)+OpenAlex 论文
python mining/lit_search.py reports "红利 动量" -n 5 --qtype 2              # 东财策略/宏观研报，标题关键词过滤
python mining/lit_search.py reports --stock 600519 -n 5                    # 个股研报（自动切 qType=0）
python mining/lit_search.py wechat "量化因子" -n 3 --full                   # 公众号搜索（搜狗，需 wechat-toolkit）
python mining/lit_search.py read "https://mp.weixin.qq.com/s/..."           # 直读公众号文章（最稳）
```

实测样例（2026-12-16）：

- `papers "limit up momentum China A-share"` → 3 篇 q-fin 论文（金融网络动量、截面动量迁移排序、Hurst 指数动量择时）；默认限定 `cat:q-fin.*` 防止 momentum/limit 命中天体物理同词异义文献；OpenAlex 共享额度偶发 429，自动降级只用 arXiv；
- `reports "红利 动量"` → 近 180 天扫描 300 篇策略研报命中 4 篇，附详情页 + PDF 链接（东财接口免 key）；
- `read` 公众号 → 12.9k 字全文稳定抽出（无需登录）。

搜狗公众号搜索常限流返回 0——此时降级为 `read <URL>` 直读；所有检索支持 `--json`，结果直接喂给 agent 的 `concise_knowledge`，来源 URL 写进 spec 留痕。


## 架构

```
strategy_kit/
├── data.py      DailyPanel: sqlite 长表 → 宽表，模块级缓存；stock/etf/fund_nav 构造器
├── pool.py      stock_pool / index_members(PIT) / etf_pool / fund_pool
├── backtest.py  BacktestSpec → run_backtest → BacktestResult(nav/picks/turnover/n_picks)
├── metrics.py   risk_metrics / window_returns / risk_return_table（年化 ×252）
└── paper.py     PaperBook: create → set_target → rebalance → mark → report

mining/          AI 挖掘循环（协议 + 执行器，可选，不依赖引擎内部）
├── run_round.py   五步循环执行器：回测 + 池去重 + composite 评分 + 落盘
├── lit_search.py  免费文献检索：论文(arXiv/OpenAlex) / 研报(东财) / 公众号(搜狗+直读)
└── rounds/        每轮假设 spec（round_N.json，模板 _template.json）
```

数据流：`data.load()` 产出宽矩阵 → 你计算 `signal`（框架不绑定任何因子逻辑）→ `run_backtest` → `metrics` 出表 → `PaperBook` 把同一套目标权重带进模拟。

约定：

- 净值：调仓日收盘成交，调仓间 buy-and-hold，组合为持仓增长曲线均值，首个信号前 nav=1
- 换手：单边 `Σ|Δw|/2`，成本 `cost_bps × 换手` 在调仓日从净值扣除
- 零硬编码路径：数据库、csv、parquet、账本目录全部是参数

## 数据要求

引擎只有**一个核心契约**和**若干可选加载器**。核心契约可以用*任何*数据源满足——加载器只是快捷方式。

### 核心契约（`run_backtest` 实际消费的东西）

| 参数 | 类型 | 标准 |
|---|---|---|
| `close` | `pd.DataFrame` | index = 交易日 `DatetimeIndex`；columns = 证券代码；值 = **复权**收盘价（前复权或后复权，但须一致）；按日期升序 |
| `signal` | `pd.DataFrame` | 与 `close` 同 index/columns 形状；值 = 打分，**越大越优先**（引擎取 top `top_n`）；`NaN` = 当日不可选 |
| `benchmark` | `pd.Series`（可选） | index = 日期，值 = 基准净值（或日收益，框架自动判别）；内部 ffill 对齐 |
| `spec` | `BacktestSpec` | `rebalance` ∈ `'D'|'W'|'M'`；`top_n` int 或 float(0,1]；`cost_bps` float |

因为都是普通 DataFrame，你可以从 parquet、csv、API 客户端、数据仓库——任何东西构建。引擎从不打开网络连接。

### 可选加载器——期望 schema

| 加载器 | 数据源 | Schema |
|---|---|---|
| `stock_daily(db)` | sqlite 表 `stock_adj_close` | `stockid` TEXT（如 `600519.SH`）、`trade_date` TEXT `YYYYMMDD`、`value` REAL（复权收盘） |
| `etf_daily(db)` | sqlite 表 `etf_volume` | `fundid`、`trade_date` `YYYYMMDD`、`adj_close` REAL |
| `fund_nav_daily(db)` | sqlite 表 `fund_nav` | `fundid`、`trade_date` `YYYYMMDD`、`nav_adj` REAL |
| `stock_pool(csv)` | CSV | 列 `stockid`，带交易所后缀 `.SZ` / `.SH` / `.BJ` |
| `index_members(parquet, indexid, date)` | parquet | 列 `indexid`、`repor_date`、`stockid` —— **PIT 快照**：每个披露日每个成分一行；加载器取 `repor_date <= date` 的最新快照（永不前视） |
| `etf_pool(db)` | sqlite 表 `etf_volume` | 列 `fundid` |
| `fund_pool(db, where)` | sqlite 表 `fund_info` | `where` 子句引用的分类列（如 `"投研一级分类='主动权益'"`） |

健壮性：`DailyPanel` 以**只读**打开 sqlite、日期解析为 `YYYYMMDD`、脏值字符串自动转 `NaN`。

### 数据可以从哪来

以下任何来源（或你自己的仓库）都行——导出/加载成上面的 schema，或跳过加载器直接构建 DataFrame：

| 来源 | 适合 | 备注 |
|---|---|---|
| **Wind** | 机构级全覆盖（价格、指数成分、基金净值） | 付费终端 / API |
| **Tushare Pro** | 日频价格、指数权重、基金数据 | token 制，免费额度 |
| **Akshare** | 免费价格/池，抓公开站点（东财/新浪/巨潮） | 免费，schema 需清洗 |
| **Baostock** | 免费历史日 K 线含复权因子 | 免费，仅 A 股 |
| **东财 / 新浪 / 腾讯公开接口** | DIY 快速拉取 | 有限流、易失效 |
| **Qlib 数据导出** | 你已在用 Qlib | 自行导出 csv/sqlite 再 pivot |
| **你自己的 ETL / 数据湖** | 生产流水线 | 匹配上面 schema 即可 |

## 接入你自己的 agent

strategy-kit 刻意**不含 LLM、不含策略逻辑**。你的 agent（或你）产出 `signal` DataFrame，引擎确定性离线计算——可以安全跑在任何 agent 沙箱里。

典型接线：

1. **信号来源**：你的因子库输出、ML 模型横截面预测、手写规则——或 agent 运行时生成的代码。
2. **建议的研究循环**（我们内部跑的模式）：*先用 `lit_search` 调研论文/研报/公众号喂假设 → 提出结构化假设 → 实现信号 → 回测 → 对照当前最优候选生成反馈（如年化收益改善才准入池）→ 记录结果*；失败运行留作负反馈，与已有候选横截面相关性 >0.99 的信号去重。
3. **集成示例**：
   - **Claude Code / 任意编码 agent**：把本 README + 你的数据路径给它，它写信号代码并调 `run_backtest`——整轮循环在 agent 会话内完成。
   - **自建 LLM 流水线**：编排器按假设产出信号函数，跑上面的循环，候选存 JSON/CSV 台账。
   - **全自动研发**：[RD-Agent](https://github.com/microsoft/RD-Agent) 提出并实现因子；想要更轻、零依赖的回测核心，把它的 Qlib 执行器换成本框架。

引擎是确定性的：相同输入 → 相同输出，agent 运行可复现、可审计。

## 路线图

- **对冲与衍生品**：股指期货对冲叠加、期权保护腿（已规划——投顾场景无边界）
- 组合权重方案（风险平价等）、滑点模型、多标的联合回测
- PyPI 发布、CI（selfcheck 即测试套件）、类型标注

## 测试

```bash
python tests/selfcheck.py        # 断言组：净值/picks/成本/指标表/月末标签对齐/模拟盘含全仓换股现金不为负
python examples/momentum_demo.py # 端到端演示：回测 + 指标 + 模拟盘
```

## 许可

MIT —— 见 [LICENSE](LICENSE)。

回测结果不构成投资建议。
