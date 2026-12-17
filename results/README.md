# 最终成果

| 路线 | 阅读入口 | 证据边界 |
| --- | --- | --- |
| 泛化验收 | [第五次工作报告](research/FINAL_RESEARCH_REPORT.md) · [协议](generalization/PROTOCOL.md) | 全集复测 93.69%，留出 93.42%，外部两来源宏 F1 等权增量 +0.0157 |
| 通用方法复评 | [外部开发与整集盲测](general_nli/README.md) | 原 BF16 基模整集盲测 3,517/4,407（79.80%），宏 F1 为 0.8353，披露上轮开发暴露 |
| 第二轮新题 | [benchmark_1209 结果](benchmark_1209/README.md) | 按来源和世界留出；冻结方法首次确认 571/590 |
| NLI | [独立开发确认](nli/README.md) | V11–V13；当前保留的可运行方法 |
| 受控比较 | [NLI 与 PJ v3](controlled/README.md) | V15 修订后的合成题比较 |
| 微调 | [27B LoRA](finetune/README.md) | V16 历史开发保留评估；含测试暴露披露 |
| 同条件比较 | [统一 BF16 评估](comparison/README.md) | V17 历史开发数据，非独立盲测 |
| 融合 | [一天版最终结果](fusion/README.md) | V18 一天版完成；未达到成功标准 |
| PJ | [阶段报告与证据](pj/README.md) | 全量开发评估，包含原测试样本 |

[最终汇报 PDF 与源码](../docs/presentation/README.md) · [当前 NLI 方法](../docs/methods/nli.md)

各路线 README 是当前阅读入口。其他报告、JSON、CSV 为按原字节保存的冻结证据，可能包含运行当时的路径、命令和全轮审计说明；这些旧命令不是当前可运行入口，旧路径不是新增依赖。

[主仓库来源清单](main_sources.json)与[辅助路线来源清单](worktree_sources.json)记录原路径、来源提交、新路径及哈希。部分原始回执和权重位于 Git 忽略的 `outputs/`，仅在本机存在，克隆仓库不会包含它们。具体恢复及保留范围见[维护说明](../docs/maintenance.md)。
