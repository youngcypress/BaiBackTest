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
  ├─ ④ T+1 成交+净值 信号日 t 的仓位在 **t 的下一交易日收盘成交**（不与信号同日）；
  │                   成交间每股 buy-and-hold，组合=持仓内增长曲线均值；
  │                   成本 cost_bps × 证券成交名义（买/卖各收单边费率）；
  │                   可选 can_buy/can_sell 掩码：涨停不可买、跌停不可卖、停牌两侧都不可，
  │                   未成交的腿顺延逐日重试（卖先于买、买单受现金约束）；
  │                   首个信号前 nav=1（空仓），信号在最后交易日无成交日不建仓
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

- **净值**：信号日收盘出信号、**下一交易日收盘成交（T+1）**；成交间每股 buy-and-hold；组合 = `仓位 × 持仓增长均值 + (1−仓位) × 1`（现金零收益）；首个信号前 nav=1；信号日在最后交易日（无次日可成交）不建仓。
- **成本**：`cost_bps × 证券成交名义 Σ|Δw_证券|`（买腿+卖腿各按单边费率收，首仓 1 条腿、全换仓 2 条腿；现金腿不收费），在成交段从净值扣除。`turnover` 字段仍报**单边换手率** `Σ|Δw|/2`（含现金腿，供展示/换手分析，勿直接乘单边费率当成本）。
- **夏普**：**CAGR / 年化波动（rf=0）**，非常规的 `日均收益×252/波动` 口径；短窗口下两者可差数倍，对外报告请注明口径。
- **卡玛**：`CAGR / |最大回撤|`；窗口内无回撤（maxdd=0）时返回 `None`（不返回 inf，避免 JSON 序列化炸前端）。
- **年化**：统一 `periods_per_year=252`。
- **总仓位**：`BacktestSpec.exposure`（0~1，默认 1=满仓）。float 固定仓位，或 `date→仓位` 的 Series（择时模型输出，每个调仓日取 ≤ 该日最后一个值）。降仓=卖出，**计入换手成本**。
- **执行假设（未建模）**：信号日收盘 → **次日收盘价**成交（close-only 引擎无开盘价；要 T+1 开盘成交请自带 open 面板，本引擎不提供）；**不模拟滑点、卖出印花税、竞价量/成交量比例撮合**。回测结果≠实盘可复现，勿直接用于实盘决策。
- **涨跌停/停牌（框架级可选）**：`can_buy` / `can_sell` 传 date×code 布尔宽表，`False`=当日不可成交（缺失=True）；**涨停不可买（`can_buy=False`）、跌停不可卖（`can_sell=False`）、停牌两侧皆 `False`**；收盘价 `NaN` 也自动视为不可成交。**未成交的腿顺延**：之后每个交易日重试，卖单先于买单、买单受可用现金约束（现金不足部分成交、余量继续挂单），直到成交或被下一次调仓目标覆盖。掩码由调用方按本地数据构造（引擎只收复权价，不含涨跌停状态；构造示例见踩坑清单第 9 条）。
- **基准口径陷阱**：等权基准必须用收益净值 `(1 + close.pct_change().mean(axis=1)).cumprod()`；`close.mean(axis=1)` 是价格均值（高价股主导、不复利），不是组合净值，足以颠覆超额收益结论。
- **复权口径**：`close` 建议用**后复权价**——前复权以最新价为锚，每次分红改写整条历史（不可复现），且除权日附近会产超涨跌停的虚假跳变污染动量信号。

## 因子处理参考

`strategy_kit.factors` 沉淀了多年因子研究的通用处理逻辑。流水线四步：

```
原始因子 → winsorize(截面去极值) → standardize(z-score) → neutralize(行业中性) → rankpct(0-1 打分)
```

一站式入口 `preprocess(factor, industry, log_mkv, method='siz_ind', out='rankpct')`。
两条铁律：**截面按日算，禁止全样本混算**；**打分用 rankpct、IC/回归用 z-score，两套口径不混用**。

按因子类别的一般化处理：

| 类别 | 关键处理 | 经验与坑 |
|------|---------|---------|
| **财务**（ROE/增速/质量） | 先 `t1_effective`（公告日 T+1 生效），再去极值→行业中性 | 跳过 T+1 会把 1D IC 虚高到清零级失真；增速类长尾极重，用 MAD 而非 3σ；季频因子按季重算、勿日频（财报间日频重算只引入噪声）；ROE 类截面分布特殊，可单独处理不做统一缩尾 |
| **分红**（股息率/支付率） | 同财务：`t1_effective`；支付率截断 200% 后再进截面 | 近 3 年累计分红/净利润 口径要处理亏损年（分母≤0 记 NaN 不记 0）；股息率本身是价格分母，价格腰斩会让它"被动变贵"，跨期比较用分位不用原值 |
| **估值**（PE/PB） | 两套口径：**自身历史分位** `ts_percentile`（买点便宜度）vs **横截面分位**（相对便宜度），不可混用 | PE 为负时置 NaN 或换 PB 单边算，勿让负 PE 参与排序；有效历史点 <5 记 0.5（中性）；负 PE/极端值先 winsorize 再 rank 会失真——排名类因子跳过 3σ/z-score 直接 rank（`method='rank_ind'` 同理） |
| **量价**（动量/波动/换手） | 不需要 `t1_effective`（收盘算、次日用由回测引擎信号对齐保证） | 用后复权价；`pct_change` 首行必 NaN 勿填 0；动量/波动窗口内停牌股保持 NaN（不前向填充价格）；换手率截面分位跨市值可比，原值不可比 |
| **基金产品**（净值/业绩） | 无公告对齐问题（净值 T 日晚披露）；缺失净值不 fillna(0) | 幸存者偏差：回测池必须含期间清盘基金；分红除息日净值序列要复权；日频 ffill 上限截断（长期停牌/清盘前的陈旧净值会污染） |
| **合成打分** | 各子因子先各自 rankpct，再加权求和；池内再转池内分位定级 | 子因子必须**整列 rank**（分组内 rank 产生组间不可比）；分位数并列用 `rank(method='average')`；跨池分数只比分位不比原分（池间分布不同） |

三个反复踩过的通用坑：

1. **短样本 IC 假象**——窗口短 + 原始值趋势污染可让 10% IC 是假的；判定有效性用滚动同号率 + 分年不衰减，不用单段 IC。
2. **前视三雷**——财报因子公告日生效、行业分类用当期回溯（PIT）、信号 reindex 到价格日历丢月末标签（`run_backtest` 已内置修复）。
3. **中性化顺序**——先去极值再回归（否则极端值拉偏系数）；行业中性哑变量当日成分，市值用对数市值。

## 时序信号体检参考（timing）

`strategy_kit.timing` 用于**择时 / 市场状态类指标**的预测力体检——与上面的横截面因子框架互补
（横截面：多资产某日截面；时序：一条指标序列 vs 一个基准）。不做回测，只回答：
**这个指标值不值得信、该怎么用**。

```python
from strategy_kit import TimingSpec, evaluate_timing_signal, evaluate_timing_panel

r = evaluate_timing_signal(indicator, bench_close, bench_alt_close=alt_close)
r.verdict        # 通过 / 弱 / 不通过 / 历史不足 / 样本不足
r.best_h         # 最佳前瞻期（同等级取更短周期）
r.role           # 前瞻·单调 / 极值反转 / 极值同向 / 单端门槛 / 弱前瞻 / 状态同步
r.per_horizon[20]['ic_full'], r.failed_gates

# 批量：{指标名: Series} → 汇总 DataFrame（按 verdict、|IC| 排序）
df = evaluate_timing_panel({'ind1': s1, 'ind2': s2}, bench_close, alt_close)
```

核心口径（全部防前视）：

- 指标先转**滚动分位** `rolling(250, min_periods=120).rank(pct=True)`，IC 也在这个分位口径上算。
  原始值含趋势会被污染（实测：收益一致性原始值 IC +0.112 → 分位口径 -0.006）。
- 未来收益 `f = bench.shift(-h) / bench - 1`，默认 `horizons=(5, 20, 60, 120)` 交易日。
- `IC = Spearman(分位, 未来收益)`，每个前瞻期独立判。

判定「通过」的门槛（全部满足，详见 `timing.py` docstring）：

| 门槛 | 为什么 |
|------|--------|
| 独立样本 `n//h ≥ 30` | 前瞻期重叠：690 行跑 120 日只有 5 个独立点，IC 会虚高到 -0.57 |
| 跨度 ≥ 3 年 | 2 个年份的「同号率 100%」没有统计意义 |
| `\|IC\| ≥ 0.05` | 效应量下限 |
| 滚动同号占比 ≥ 70%（500 日窗 / 20 步长） | 方向稳不稳（比逐年同号更平滑） |
| 近 2 年滚动 IC 不与全样本反号 | 现在还灵不灵（允许衰减，不允许反转） |
| 换基准同向且 `\|IC_alt\| ≥ 0.03` | 防「只是大小盘风格」（不给 bench_alt 则跳过） |
| 置换检验 `p ≤ 0.05` | 非参数显著性（打乱指标 rank 200 次） |
| 档位单调（或 `\|spearman\| ≥ 0.7`） | 才给「当前分位 → 该档历史胜率」 |

**非线性同样算数**——只测单调会漏掉极值型（如「发行冰点 / 狂热」两端都反转）：

- **极值反转 / 极值同向**：U 型（两端 > 中间）或倒 U 型（两端 < 中间）
- **单端门槛**：只有最高或最低档显著偏离中间
- 极值显著性用置换检验 `p_extreme ≤ 0.05`（纯 numpy，不依赖 scipy）
- 极值型指标同样可判「通过」，但不挂「当前档胜率」，挂「两端档胜率」

两个致命误判，使用时先自查：

1. **短样本 IC 假象**——1.5 年窗口测出 IC 10%+，拉到 16 年变成 0；判定用滚动同号 + 近 2 年，不用单段 IC。
2. **原始值 vs 分位混口径**——图/报告展示原始值、IC 却按分位算，两边对不上；展示要同步画滚动分位（`ts_percentile`）。

## 特性

- **日频面板**：sqlite 长表 pivot 成 date×code 宽表（复权价），按 (db, table, columns) 模块级缓存
- **产品池**：股票池 / 指数成分（PIT 历史快照）/ ETF 池 / 基金池——路径传入
- **回测引擎**：D/W/M 调仓、top-N 横截面选股、T+1 成交（信号日收盘→次日收盘）、涨跌停/停牌顺延（可选 `can_buy`/`can_sell` 掩码）、等权 buy-and-hold 日频净值、按证券成交名义计单边费率成本
- **风险指标**：年化收益/波动/夏普/最大回撤/卡玛 + 5 窗口收益表（近1月/近3月/今年以来/近1年/成立以来）
- **夏普显著性**：`sharpe_significance(nav, n_trials=N)` 给出 PSR（概率夏普）与 DSR（通缩夏普，按试验次数上调基准夏普）——多轮挖掘挑最优时防自欺，纯标准库
- **模拟盘账本**：目标权重 → 收盘成交 → 盯市 → 落盘，可断点续跑
- **文献检索**：`mining/lit_search.py` 免费论文（arXiv/OpenAlex）/ 研报（东财）/ 公众号（搜狗+直读），纯标准库，喂假设生成
- **时序信号体检**：`timing.py` 滚动分位 IC + 六道门槛 + 极值反转/门槛型 + 五类定位（前瞻/极值/弱/同步），纯 pandas/numpy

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
spec = BacktestSpec(rebalance='M', top_n=0.1, cost_bps=5)   # exposure=0.8 可留 20% 现金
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

`python examples/momentum_demo.py`——合成数据、固定种子、可复现：20 日动量信号、月调仓、前 10%、单边 5bps 成本。结果：**年化 9.4% / 波动 10.1% / 夏普 0.82 / 最大回撤 −20.1% / 卡玛 0.41**，35 次调仓；同一套目标权重顺进 `PaperBook` 模拟盘（成交 6 笔、单笔换手 0.74%、账本 12 行落盘）。读数前先看上文《关键口径与执行假设》——夏普是 CAGR/vol 口径，等权基准必须用收益净值。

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


### 案例 4：从证伪到定稿——六战法研究方法论（2026-12 实战记录）

一套"六战法"选股体系的 11.9 年回测迭代，沉淀出可复用的**假设驱动研究流程**（数据与结论私有，方法开源）：

1. **先测信号质量，再定离场纪律**：任何新信号先跑 `event_study`（单笔胜率/盈亏比/均值），用**止损取舍定理**决定离场——高质量信号（胜率≥40%、盈亏比≥1.5）止损毁期望须固定持有；低质量信号（胜率~33%）止损是保护必须带。同一止损规则在两类信号上方向相反，实测相差 86pp。
2. **失效换假设阶梯**（`mining/README`）：策略证伪后禁同方向调参，按 **状态门控 → 标的层级 → 收益来源替换** 升级。实例：个股追涨 -81% → 牛熊滤网 +26% → 牛市+AD龙头 +62%；双均线 -65% → 换反转信号 +120%。
3. **门控方向定理**：滤网必须与收益来源同向——追涨要牛市门控，反转要熊市机会（反向实测 +120%→+16%）。
4. **文献一致性检验**：外部研报的策略层数字要用其自身信号统计做 sanity check（单笔均值×年轮次=算术年化上限），对不上则只采信已复现的信号层。本案例中某券商"年化17.17%"按其表3 单笔 +0.69% 推算上限仅 3.9%，信号层复现（胜率 40.6% vs 41.7%）而策略层不可重建。

## 实战踩坑清单（2026-12 六战法项目沉淀）

以下每条都是**真实踩过并修复**的坑，用本框架做研究前建议先扫一遍：

### 1. 确定性：`set` 迭代顺序随进程随机

同一份代码两次跑出不同净值（实测熟波 1.93 vs 1.33），根因是 `set` 遍历顺序随进程哈希种子变化，导致持仓补位顺序不同。**一切集合遍历改 `dict`/`list` 保序**；浮点求和也走 `sorted(set(...))`。验收方法：同一命令连跑两次 `diff` 输出必须为空。

### 2. 列宇宙对齐：宽表列数不一致会静默错位

不同数据源列数不同（价格 5,590 列 vs 市值 6,652 列，市值含无行情股）。`Series.reindex(index=...)` 只对齐行、不对齐列，后续 `DataFrame & Series` 会按行广播出全错掩码（实测 ST 掩码全 False → 策略永远空仓、净值恒 1.0）。
**规则：任何跨表运算前先 `reindex(index=close.index, columns=close.columns)`**；按代码索引的 Series 与 `date×code` 宽表运算，必须对齐到 columns 再广播。

### 3. 单位核对：每股 vs 总量混算会恒≈0

`div_3y`（每股累计分红）÷ `npc_ttm`（总净利润）≈ 0.0000x，除出来看着像正常数值、分位也照常算，**但因子实际已死**。同一因子里的每一项必须先统一量纲（每股÷每股、总量÷总量）。总股本可用 `市值/每股价格` 近似。
**实操建议：把因子算法写成"公式 + 真实股票手算算例"**——数字写出来给人看等于强制做单位核对，本项目就是靠这一步抓出 DY 因子的单位 bug（修复后长线年化 11.2%→8.9%）。

### 4. 展示层必须程序化自查

报告/HTML 里的数字与 CSV 结果不一致是高频事故（实测：表头顺序与渲染顺序错位导致夏普/回撤两列对调；KPI 卡手写定稿数字、表格却是旧版本，出现"年化正、累计负"的矛盾）。
**规则：所有展示数字从结果文件读取，禁止手写；生成后用脚本逐格比对**（行×列全量 + 汇总卡片），并检查符号自洽（正年化 ⇒ 正累计）。

### 5. 性能：不要在事件循环里做 rolling

`on_close(t, i)` 每个交易日调用一次，内部若写 `close.rolling(20).mean()` 等于每天重算全历史（实测 2,400 天 × 5,590 列 → 内存溢出）。**所有 rolling/分位在循环外预计算成宽表**，循环内只做 `.loc[t]` 切片。

### 6. 归因先分离"信号"与"执行"

策略亏钱时先做两件事再谈改参数：
- **事件研究**（`event_study`）：单笔胜率/盈亏比，判断信号本身有没有正期望；
- **成本对照**：`cost_bps=0` 重跑，量化摩擦占比。
实测趋势策略年化 -13.6%，其中成本只占 1.1pp，**信号入场后 20 日超额 -1.9%**——改参数救不了，必须换假设。

### 7. 长样本 > 短样本，但要注意起点效应

同一策略 2015 起算与 2024 起算结论可能相反（起点在高位/低位）。**报告必须写明区间起点**，跨版本对比用同一区间。

### 8. 执行时点与成本口径：别让信号日当日成交、别把单边成本只收一半

- **信号日收盘出信号，不可能同日收盘成交**（零延迟=前视）。引擎已内置 T+1：信号日 t 选股、t 的下一交易日收盘成交；最后交易日的信号无成交日、不建仓。实测六战法项目趋势策略从旧口径（当日收盘等价）的 3.96% 降到 1.61%——突破信号次日常跳空高开，同日成交把跳空收益白算进去。
- **成本**：`cost_bps` 是**单边费率**（买/卖各收）。全换仓买+卖 2 条腿应扣 `2×cost_bps`；用"单边换手率 `Σ|Δw|/2` × 单边费率"只收了一半。首仓 1 条腿扣 `1×cost_bps`。现金腿不收费。

### 9. 涨跌停与停牌：涨停禁买、跌停禁卖、未成交顺延

A 股回测最大失真源之一。主流通行做法（聚宽/米筐/Qlib 等）：
- **方向不对称**：涨停不可买（可卖）、跌停不可卖（可买）、停牌两侧均不可；
- **判定**：精确法用涨跌停价（前收×(1±涨跌幅限制)，四舍五入到分；主板 10%、ST 5%、创业板/科创板 20%、北交所 30%）与当日开盘/收盘/高低价比较（一字板=开盘即封死，收盘封板=收盘价等于涨跌停价）；近似法用日收益阈值（Qlib `limit_threshold`≈9.5%）；
- **未成交单**：简化派当日撤单；稳健派**顺延**——挂单次日重试直至成交（Qlib 未成交订单保留到下一 bar、实盘模拟一致）。部分平台再按成交量/封单量比例做概率成交（需盘口/成交量数据，精度收益有限）。

本引擎按稳健派实现：`can_buy` / `can_sell` 掩码（或收盘价 `NaN` 自动禁）→ 涨停不可买、跌停不可卖 → 未成交腿挂 pending 逐日重试，卖单先于买单、买单受现金约束，直至成交或下次调仓覆盖。掩码构造示例（用未复权价+前收）：

```python
limit_pct = pd.Series(0.10, index=codes)          # 按板块/ST 调整：双创 0.20、ST 0.05、北交所 0.30
up = (raw_close >= (prev_close * (1 + limit_pct)).round(2) - 1e-6)
dn = (raw_close <= (prev_close * (1 - limit_pct)).round(2) + 1e-6)
susp = raw_close.isna() | (volume == 0)
res = run_backtest(close, signal, spec, can_buy=~(up | susp), can_sell=~(dn | susp))
```

注意：涨跌停判定必须用**未复权价+前收盘**，引擎的 `close` 是复权价（除权日会假触发）。

## 架构

```
strategy_kit/
├── data.py      DailyPanel: sqlite 长表 → 宽表，模块级缓存；stock/etf/fund_nav 构造器
├── pool.py      stock_pool / index_members(PIT) / etf_pool / fund_pool
├── backtest.py  BacktestSpec → run_backtest → BacktestResult(nav/picks/turnover/n_picks)
├── metrics.py   risk_metrics / window_returns / risk_return_table（年化 ×252）
├── timing.py    时序信号体检：evaluate_timing_signal / evaluate_timing_panel（滚动分位 IC + 门槛 + 极值）
└── paper.py     PaperBook: create → set_target → rebalance → mark → report

mining/          AI 挖掘循环（协议 + 执行器，可选，不依赖引擎内部）
├── run_round.py   五步循环执行器：回测 + 池去重 + composite 评分 + 落盘
├── lit_search.py  免费文献检索：论文(arXiv/OpenAlex) / 研报(东财) / 公众号(搜狗+直读)
└── rounds/        每轮假设 spec（round_N.json，模板 _template.json）
```

数据流：`data.load()` 产出宽矩阵 → 你计算 `signal`（框架不绑定任何因子逻辑）→ `run_backtest` → `metrics` 出表 → `PaperBook` 把同一套目标权重带进模拟。

约定：

- 净值：信号日收盘出信号 → 次日收盘成交（T+1）；逐日盯市、股数记账；首个信号前 nav=1
- 换手：单边 `Σ|Δw|/2`（计划口径，含现金腿）；成本 `cost_bps × 实际成交名义`（买/卖各收单边费率），成交当日从现金扣除
- 涨跌停/停牌：`can_buy`/`can_sell` 布尔掩码，`False`=不可成交；未成交的腿挂单顺延逐日重试，直到成交或下次调仓覆盖
- 零硬编码路径：数据库、csv、parquet、账本目录全部是参数

## 数据要求

引擎只有**一个核心契约**和**若干可选加载器**。核心契约可以用*任何*数据源满足——加载器只是快捷方式。

### 核心契约（`run_backtest` 实际消费的东西）

| 参数 | 类型 | 标准 |
|---|---|---|
| `close` | `pd.DataFrame` | index = 交易日 `DatetimeIndex`；columns = 证券代码；值 = **复权**收盘价（前复权或后复权，但须一致）；按日期升序 |
| `signal` | `pd.DataFrame` | 与 `close` 同 index/columns 形状；值 = 打分，**越大越优先**（引擎取 top `top_n`）；`NaN` = 当日不可选 |
| `benchmark` | `pd.Series`（可选） | index = 日期，值 = 基准净值（或日收益，框架自动判别）；内部 ffill 对齐 |
| `spec` | `BacktestSpec` | `rebalance` ∈ `'D'|'W'|'M'`；`top_n` int 或 float(0,1]；`cost_bps` float；`exposure` float 或 date→仓位 Series（默认 1） |
| `can_buy` / `can_sell` | `pd.DataFrame`（可选） | date×code 布尔宽表，`False`=当日不可成交（涨停不可买 / 跌停不可卖 / 停牌两侧均 False）；缺失=True；不传=全可成交 |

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
