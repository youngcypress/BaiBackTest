# 策略挖掘循环（AI self-driving strategy mining loop）

借鉴 [microsoft/RD-Agent](https://github.com/microsoft/RD-Agent) 的 factor loop 机制（**只借机制、不引依赖**——RD-Agent 绑定 Linux+Docker+Qlib），落成一个零 LLM 依赖、可审计的五步循环。挖掘器可以是人、可以是 coding agent；本目录只提供**跑批执行器 + 协议**，假设由你（或你的 agent）写进 `rounds/round_N.json`。

## 五步协议（每轮）

1. **Propose**：结构化假设写进 `rounds/round_N.json`——`hypothesis`（一句话）/ `reason` / `concise_observation`（上轮观察）/ `concise_justification`（为何值得试）/ `concise_knowledge`（教训沉淀）+ 完整 spec（信号/样本/调仓/top_n/cost）。前几轮"简单低换手先试"，之后"高 IC 方向、避开池内高相关"。
2. **Implement**：按信号纪律写 `signal`（date×code 打分，NaN=不可选；只用 ≤ 调仓日已公开信息，禁止前视写法）。
3. **Run**：`python run_round.py rounds/round_N.json` —— 内含 IC 计算、回测、composite 评分。
4. **Feedback**：与池内 SOTA 对比（**年化提升即入池**），产出 `observations / evaluation / new_hypothesis / decision`。
5. **Record**：spec+结果+feedback 自动落盘 `candidate_pool.json`（只增不删）。

## 停止条件与预算（防无限挖掘）

- **总轮数上限**（如 12 轮）；
- **连续 2 轮 decision=false 即停**（边际枯竭）；
- 或连续 2 轮年化提升 < 0.5pp。
- 达到任一条件 → 循环结束，出**总结报告**（SOTA 演进、全部口径知识、负反馈清单、下一步建议）。

## 多 agent 自检（每轮 verify）

`run_round.py` 落盘后，由**独立审查方**（不看 runner 实现）完成：

1. **独立复算**：自己写代码重算 rank_ic/ic 与 runner 输出比对（偏差 >0.01 → FAIL）；
2. **合理性**：mdd≤0、sharpe≈arr/vol 自洽、调仓次数≈区间月数、期末净值与 arr 自洽；
3. **协议合规**：与全池信号重算 |spearman| ≤0.99、signal 无前视写法（负向 shift、用了 > 当日的数据）；
4. **decision 复核**：入池/不替换判定是否正确。

FAIL → 该 entry 标记 `invalid: true`（不删行），不参与 SOTA 竞争。

## 防线

- 去重：与**池内全部历史信号**截面日均 |spearman| > 0.99 → 拒绝本轮（历史信号按其**自己的** spec.factors 加载，防同名别名串数据源）；
- 回测异常也 append 一条 `decision=False` 负反馈再 raise，不静默丢轮次；
- **入池 ≠ 上线**：候选池只产 spec+报告；上线前须完整研究报告 + 人工审批。

## 复合分权重（RD-Agent bandit 借鉴）

`composite = .1·ic + .1·icir + .05·rank_ic + .05·rank_icir + .25·arr + .15·ir + .1·(−mdd) + .2·sharpe`
（入池判定只看 arr 提升；composite 用于横向排序参考。）

## 用法

```bash
cp rounds/_template.json rounds/round_1.json   # 填假设 + spec.paths 数据路径
python run_round.py rounds/round_1.json        # 回测 + 去重 + 落盘
MINING_POOL=/tmp/test_pool.json python run_round.py rounds/round_1.json  # 临时池自检
```

`spec.paths` 指向你自己的数据（sqlite 价格库 / 股票池 csv / 基准 csv / 可选因子缓存），引擎本身零数据源依赖——见 `rounds/_template.json` 注释。

## 实战记录（reference run）

10 轮、预算 12、连续 2 负即停：入池 5 个候选，SOTA 从 14.0% 推到 17.1%（+3.1pp 全部来自单变量受控对照），沉淀 3 条口径级知识（自身历史分位=价值陷阱 / 横截面行业倾斜是收益来源 / 质量腿抬 ir 不抬 ic），R9/R10 均过独立 verify。实战数据与研究报告属私有部署产物，不随本仓库分发。
