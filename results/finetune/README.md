# V16：27B LoRA 最终成果

[结果](RESULTS.md) · [指标](results.json) · [逐条预测](predictions.csv) · [协议](PROTOCOL.md) · [训练数据说明](TRAINING_DATA.md) · [审计](audit.json)

三个种子在同一冻结开发保留集上评估：基础基线 116/120，三个适配器为115、116、116；挑战基线101/141，三个适配器为138、139、135。

**封存工程要求未完全通过。** 历史全量工程测试曾读取原始全集和原测试文件；不能把后来通过的检查视作消除该暴露。详见[偏差披露](DEVIATIONS.md)及[数据访问审计](data_access_audit.json)。训练、选型和模型评估使用冻结开发数据，不是独立盲测。

当前目录保留最终协议、冻结数据、审核材料、选择记录和结果。本机最终适配器在 `outputs/models/finetune27b/`：seed-42/43 的 checkpoint-e03-c00728，seed-44 的 checkpoint-e02-c00728。每份同时保留配置、回执、身份与选型元数据。

本机最终原始评估回执归档为 `outputs/evidence/finetune/final-receipts.zip`。旧训练与部署程序由 `codex/finetune-27b-baseline` 恢复，当前目录不启动训练。
