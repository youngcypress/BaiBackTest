# 策略挖掘循环（AI self-driving strategy mining loop）

借鉴 [microsoft/RD-Agent](https://github.com/microsoft/RD-Agent) 的 factor loop 机制（**只借机制、不引依赖**——RD-Agent 绑定 Linux+Docker+Qlib），落成一个零 LLM 依赖、可审计的五步循环。挖掘器可以是人、可以是 coding agent；本目录只提供**跑批执行器 + 协议**，假设由你（或你的 agent）写进 `rounds/round_N.json`。

## 假设驱动原则（2026-12-17 升级：从参数调优到假设迭代）

每轮 Propose 必须通过**辩证四问**（写进 spec.reason，缺一不跑）：

1. **钱从哪来**：收益的经济来源是什么（谁付钱给你）？
2. **为何存在**：这个钱为什么没被套利掉（行为偏差/制度约束/风险补偿）？
3. **依据三源**（spec.literature 必填，执行器强制）：`ledger:<因子名>`（自家因子台账 IC）/ 论文研报 URL（lit_search 产出）/ `theory:<代表人物或理论>`（如 利弗莫尔"绝不逆势"、Jegadeesh-Titman 动量）。
4. **证伪条件**（spec.falsifiable，事前写死）：什么结果说明假设错了。

**失效换假设协议（核心）**：当一轮被证伪（未达事前门槛 / IR≤0 / 连续负反馈），**禁止同方向调参**——参数调优连续上限 2 轮。必须升级假设层级，按优先序换：
- **状态门控**（加牛熊/风格滤网——很多失效是状态依赖而非方向错误）。**止损取舍定理（长江复现实战）**：止损的取舍取决于入场信号质量——高质量信号（胜率≥40%、盈亏比≥1.5）止损毁期望（突破回踩是洗盘），须固定持有；低质量信号（胜率~33%）止损是有效保护（回撤减半收益不变）。先测信号质量（事件研究胜率/盈亏比），再定离场纪律，勿默认"止损总是对的"。
**门控方向定理（第四轮实战）**：门控必须与收益来源方向一致——追涨类加牛市滤网有效（个股趋势-81%→+62%），反转类加牛市滤网反而有害（60日反转+120%→+16%，熊市超跌反弹正是反转的钱）。先问"收益在哪个状态下兑现"再选门控方向
- **标的层级**（个股→行业/主题→指数，动量类假设在 A 股个股层 IC 为负但行业层常存活）
- **收益来源替换**（追涨→股息/反转/波动溢价），回到辩证四问重新 Propose。

实战参照：同一批数据上，长线"200亿池打分"证伪后换"红利集中12只"（依据 ledger 低波动+0.125/分红+0.062）年化 1.5%→11.2%；趋势"个股突破"证伪后换"牛熊滤网"（theory: 利弗莫尔绝不逆势 + ledger: Momentum -0.076）-81%→+26%。

## 五步协议（每轮）

1. **Propose**：结构化假设写进 `rounds/round_N.json`——`hypothesis`（一句话）/ `reason`（含辩证四问）/ `literature`（三源证据）/ `falsifiable`（证伪条件）/ `concise_observation`（上轮观察）/ `concise_justification` / `concise_knowledge` + 完整 spec（信号/样本/调仓/top_n/cost）。前几轮"简单低换手先试"，之后"高 IC 方向、避开池内高相关"；失效轮走换假设协议。
2. **Implement**：按信号纪律写 `signal`（date×code 打分，NaN=不可选；只用 ≤ 调仓日已公开信息，禁止前视写法）。
3. **Run**：`python run_round.py rounds/round_N.json` —— 内含 IC 计算、回测、composite 评分。
4. **Feedback**：与池内 SOTA 对比（**年化提升即入池**），产出 `observations / evaluation / new_hypothesis / decision`。
5. **Record**：spec+结果+feedback 自动落盘 `candidate_pool.json`（只增不删）。

## 停止条件与预算（防无限挖掘）

- **总轮数上限**（如 12 轮）；
- **连续 2 轮 decision=false 即停**（边际枯竭）；
- 或连续 2 轮年化提升 < 0.5pp。
- 达到任一条件 → 循环结束，出**总结报告**（SOTA 演进、全部口径知识、负反馈清单、下一步建议）。

## 多 agent 互验（每轮，三角色）

`run_round.py` 落盘后，由三个**互相看不到对方推理**的独立角色完成（可由三个 agent/会话承担）：

1. **审计方（audit）**——防算错：
   - 独立复算 rank_ic/ic 与 runner 输出比对（偏差 >0.01 → FAIL）；
   - 合理性：mdd≤0、sharpe≈arr/vol 自洽、调仓次数≈区间月数、期末净值与 arr 自洽；
   - 协议合规：与全池信号重算 |spearman| ≤0.99 **且可选集 Jaccard ≥0.99**、signal 无前视写法；
   - decision 复核：入池/不替换判定是否正确。FAIL → entry 标 `invalid: true` 不删行。
2. **反对方（adversarial）**——防自欺：只读 spec 不读结论，回答三问——该假设的已知反例是什么？信号有没有偷看未来的路径？若结论是"有效"，找出最可能让它无效的市场状态。反对方给出的质疑必须写进下一轮 `concise_observation`。
3. **归因方（attribution）**——防运气：把本轮 SOTA 的收益分解到（信号选股 / 状态门控 / 成本 / 风格暴露），若 alpha 主要来自风格暴露（如小市值 beta）而非选股，则入池但标注 `style_dependent: true`，下一轮必须做风格中性对照。

FAIL → 该 entry 标记 `invalid: true`（不删行），不参与 SOTA 竞争。

## 防线

- 去重：与**池内全部历史信号**截面日均 |spearman| > 0.99 → 拒绝本轮（历史信号按其**自己的** spec.factors 加载，防同名别名串数据源）；
- 回测异常也 append 一条 `decision=False` 负反馈再 raise，不静默丢轮次；
- **入池 ≠ 上线**：候选池只产 spec+报告；上线前须完整研究报告 + 人工审批。

## 复合分权重（RD-Agent bandit 借鉴）

`composite = .1·ic + .1·icir + .05·rank_ic + .05·rank_icir + .25·arr + .15·ir + .1·(−mdd) + .2·sharpe`
（入池判定只看 arr 提升；composite 用于横向排序参考。）

## 多重检验校正（DSR，借鉴 QuantConnect LEAN）

跑 N 轮挑"最好的一次"，这个最好必然虚高——第 N 轮赢的其实是「N 次抽样的最大值」，不是真实 alpha。
`run_round.py` 每轮额外记录 `psr` / `dsr` / `sr0_ann`：

- **PSR**：`P(真实夏普 > 0)`，已按偏度/峰度修正；
- **DSR**：把基准夏普按池内已有轮数 N 上调后再算 PSR，`N=1` 时退化为 PSR；
- `sr0_ann`：被扣掉的"运气门槛"（年化）。

**DSR 不否决入池**（协议仍看 arr 提升，保持可审计），但 `dsr < 0.5` 会在 `evaluation` 里打 `WARN`，
报告必须写明"多轮挑选下不显著"。N 的统计口径：只数池里已记录的轮次，不用本轮结果给自己定基准。

> 实证参照：大小盘挖掘循环 12-20 的结局就是被"伪样本外"推翻（R4 全期 9.25% 但真前推 2.24%）——
> 单点最优 + 无多重检验校正 = 自欺的最短路径。

## 用法

```bash
cp rounds/_template.json rounds/round_1.json   # 填假设 + spec.paths 数据路径
python run_round.py rounds/round_1.json        # 回测 + 去重 + 落盘
MINING_POOL=/tmp/test_pool.json python run_round.py rounds/round_1.json  # 临时池自检
```

`spec.paths` 指向你自己的数据（sqlite 价格库 / 股票池 csv / 基准 csv / 可选因子缓存），引擎本身零数据源依赖——见 `rounds/_template.json` 注释。

## 实战记录（reference run）

10 轮、预算 12、连续 2 负即停：入池 5 个候选，SOTA 从 14.0% 推到 17.1%（+3.1pp 全部来自单变量受控对照），沉淀 3 条口径级知识（自身历史分位=价值陷阱 / 横截面行业倾斜是收益来源 / 质量腿抬 ir 不抬 ic），R9/R10 均过独立 verify。实战数据与研究报告属私有部署产物，不随本仓库分发。
