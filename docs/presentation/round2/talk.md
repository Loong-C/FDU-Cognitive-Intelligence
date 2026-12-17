# 第二轮答辩讲稿

[英文幻灯片](Round_2_Defense.pdf) · [可编辑源码](Round_2_Defense.tex) · [研究报告](../../../results/research/FINAL_RESEARCH_REPORT.md)

主讲 5 分钟。英文与中文为两套可选讲法，现场选一种。第 2、7 页是自拟示例。第 3 页比较旧挑战题与新虚构世界的证据长度。第 10 页沿两张矩阵最下方的 NEI 行比较金色框。第 11 页指向横轴零点，第 12 页先读左表，再读右表。

## 1　Adversarial Fact Verification（0:00–0:09）

We are Team B, Group Two. In round two, we asked when a fact checker should say it needs more evidence.

大家好，我们是第二组 B 队。第二轮我们关注一个问题，模型在什么情况下应该承认证据不足？

## 2　Task Definition and Verdict Labels（0:09–0:29）

A concert moves from Monday to Wednesday. Did it actually take place? A performance report would support the claim. A cancellation would refute it. The schedule alone leaves the outcome open. We call that not enough information, or NEI.

音乐会从周一改到了周三。它真的在周三举办了吗？当天的演出报道可以支持，明确的取消记录可以反驳。仅凭改期通知，答案是信息不足，简称 NEI。

## 3　Benchmark Design Across Two Rounds（0:29–1:01）

The labels stayed the same, but the benchmark changed. Round one separated basic skills from challenges. Each group tested a single reasoning pattern. In round two, a fictional world can test six or seven patterns. Its median passage is nearly ten times as long as a round one challenge. So we need to connect clues across sentences and check which facts actually support each claim.

两轮的三个标签没变，但题目结构变了。第一轮分基础题和挑战题，每组只考一种推理方式。第二轮改用来源文档和虚构世界。同一个世界能考六到七种推理方式，证据长度中位数达到 2,159 个字符，接近旧挑战题的十倍。模型需要通读全文，跨句找到线索，再逐条检查结论是否成立。

## 4　Round 2 Baseline Error Analysis（1:01–1:24）

We kept each source or world in a single split. At the highest reasoning setting, Qwen missed 890 items. It gave no valid label on 434 and took a side on 420 more where the evidence was insufficient. These two problems account for 96 percent of errors.

划分时，同一文档或世界的题都留在一起。在最高思考强度下，基线错了 890 题，其中 434 题没有有效标签，另外 420 题在证据不足时给出确定结论。这两类占全部错误的 96%。

## 5　BFGV-v3 Verification Pipeline（1:24–1:52）

Our method uses the same model in two roles. First, it reads the full passage at medium effort. If it exhausts its budget while thinking, we prompt it to choose a label. We keep NEI verdicts. For support or refutation, the model reviews its first answer at the highest setting. An unfinished review leaves that answer unchanged.

我们把同一个模型分成两个角色。初判用中等强度读完整段证据。如果思考耗尽预算，就引导模型结束思考并选出标签。初判为信息不足时直接保留。初判为支持或反驳时，再用最高强度复核。复核如果没能在预算内完成，就保留原答案。两个阶段都没有修改模型权重。

## 6　Error Taxonomy and Revision Rules（1:52–2:19）

The reviewer checks five types of errors. Did the model treat a rumor as fact, assume only one person could win, or extend a statement beyond its date? Did it confuse a plan with an outcome, reverse a rule, or assume an unknown fact was false? We allow a direct reversal if the evidence proves the opposite.

复核器只能针对五类错误把答案改成信息不足。第一，把传闻当事实。第二，看到一个人获奖就排除另一个人。第三，把截至某年的记录外推到更晚的时间。第四，把计划当作结果。第五，逆推规则、以偏概全，或者把无法推出的事实当成假。另有一种特殊情况，证据直接证明相反结论时，可以在支持和反驳之间互换。

## 7　Case Study of a Rescheduled Concert（2:19–2:37）

In our concert example, suppose the first verdict is support. The reviewer flags F4. The notice gives a new date, but the performance remains unconfirmed. The code matches the proposed NEI label, so the program accepts the change.

回到音乐会，假设初判是支持。复核器标记了 F4，因为通知只提供新日期，没有证实演出实际发生。错误代码和信息不足的标签相符，程序接受改判。

## 8　Round 2 Benchmark Results（2:37–3:02）

On the full benchmark, accuracy rose from 79.80 to 93.69 percent, a net gain of 612 correct answers. Both sets passed the accuracy and macro F1 targets. The held-out groups belong to the full set. We had evaluated both before, so these are retest results.

在同一批题上，准确率从 79.80% 提高到 93.69%。我们纠正了 681 道题，也新增了 69 道错误，净增 612 道正确答案。全集和留出组的准确率、宏 F1 都超过了预设门槛。留出组包含在全集内，之前已经评过多次，所以这里报告的是复测结果。

## 9　Recall by Class（3:02–3:18）

Recall improved for all three classes. The largest gain was for insufficient evidence. The baseline recognized 921 of these items. Our method recognized 1,415, a gain of over thirty percentage points.

三类召回率都提高了，提升最多的是信息不足类。1,623 道这样的题中，原来只能识别 921 道，现在可以识别 1,415 道。下面看具体减少了哪些错误。

## 10　Baseline and BFGV-v3 Confusion Matrices（3:18–3:41）

Look at the bottom row of each matrix. These are the same questions with insufficient evidence. The share incorrectly labeled as refuted fell from nearly nineteen percent to just over seven percent. Even so, definite verdicts on these questions still account for three quarters of our remaining errors.

请看两张矩阵的最后一行。对于同一批信息不足的题，误判为反驳的比例从 18.79% 降至 7.27%。但如果把误判为支持的也算上，这一行仍有 208 道错题，占剩余错误的四分之三。

## 11　External Evaluation on ANLI and ProofWriter（3:41–4:11）

We froze the method before testing it on 663 fresh items. ANLI tests natural language inference. ProofWriter tests reasoning with facts and rules. Macro F1 improved on both, and we got 21 more answers right. The average gain met our transfer criteria, but the interval crosses zero. Another batch could give a different result.

我们冻结方法后，在未用于选型的 663 道外部题上与基线做配对比较。ANLI 主要考查自然语言推理，ProofWriter 考查事实和规则推理。两者的宏 F1 都有提高，等权平均增加约 0.016，总体多答对 21 题。不过，分组重采样得到的区间跨过零，换一批题能否稳定提升仍需要验证。

## 12　Error Analysis on the External Benchmarks（4:11–4:37）

Twenty of the twenty-one extra correct answers came from items where the baseline produced no valid label. The right table isolates the second stage. Review corrected four answers and introduced three errors, for one extra correct answer overall. It helped on ProofWriter and hurt on ANLI.

外部净增的 21 题可以从两个角度看。左边按基线是否有效划分，20 题来自原本没有有效输出的样本。右边单独看复核的贡献。它一共改了 7 题，改对 4 题、改错 3 题，净增 1 题。两个表的比较对象不同，不能相加。

## 13　Conclusions and Limitations（4:37–5:00）

Our strongest result is more reliable answers. The full method also used about thirty-five percent more tokens externally. The next experiment should compare a medium-effort baseline, our first pass and the full method on fresh questions, with matched budgets. That would tell us when review earns its cost. Thank you.

总结一下，我们最有把握的收益是提高作答可靠性。外部平均生成量增加了约 35%。下一步应在新题上，用相同预算对照中等强度基线、仅初判和完整两阶段方案，找出复核值得投入的场景。谢谢大家。

## 现场问答备忘

**为什么需要新处理？** 第二轮文档题有 1,277 对正反说法，部分沿用旧挑战题来源。虚构世界中，同段证据对应 6–9 条陈述，覆盖 6–7 种机制。一个世界无法再按单一机制划分，所以评估按来源或世界整组隔离。推理时只给当前陈述和证据，要求通读全文、核对否定和规则方向。长文本和新机制是设计动机，尚未单独测出各自的因果影响。

**为什么基线用 xhigh？** 它是之前冻结的 ordinary-think 基线。两种方法使用同一个 BF16 模型，但提示词、强度、标签提取和复核预算同时变化。当前结果只能说明完整方案的差异。

**外部准确率 87.48% 为什么通过？** 项目集的门槛为 90% 和 0.88，外部用相对条件。ANLI 和 ProofWriter 等权宏 F1 从 0.8612 升至 0.8769，两个来源均提高，均未跌超 0.02。合并召回的变化为支持 +6.09、反驳 +6.09、信息不足 −1.12 个百分点，均未跌超 5 个百分点。外部合并宏 F1 为 0.8758，与等权平均的计算方式不同。

**复核真的有用吗？** 项目复核 3,147 题，改变 216 个答案。这个数只说明改判规模。外部复核 379 题，纠正 4 题，改错 3 题。平均生成量从每题 588.3 增至 796.7 token，为整套方案的成本。初判为 NEI 时不再复核，所以无法在第二阶段纠正这类误判。

**95% 区间怎么算？** 在 ANLI 的 294 组和 ProofWriter 的 36 个世界内分别有放回重采样，同一抽样同步计算基线和候选，重复 2,000 次。等权平均差为 +0.0157，区间为 [−0.0024, +0.0340]。这是验收后补充分析。

**数据出处**　[两轮对照](../../data.md) · [第二轮结构](../../../data/raw/benchmark_1209/数据说明.md) · [基线](../../../results/general_nli/metrics.json) · [复测](../../../results/generalization/attempt-005/project.json) · [外测](../../../results/generalization/attempt-005/external.json) · [配对复核](../../../scripts/research/diagnostics/README.md)
