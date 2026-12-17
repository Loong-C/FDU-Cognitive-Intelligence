# V17：同条件 BF16 比较

[结论与边界](ASSESSMENT.md) · [结果](RESULTS.md) · [指标](results.json) · [预测](predictions.csv) · [审计](audit.json)

同一27B BF16主干、相同基础120题和挑战141题，比较基线、NLI、PJ v3和三个已选LoRA。共1566个评分单元。

PJ v3 是本轮通过全部预设标准的候选。LoRA挑战准确率最高，但反驳召回下降超过门槛；NLI未达到事前改善标准。协议统一后的NLI与当前512-token API/JSON协议不同，不能直接替代V13结论。

这批数据在项目历史中已有暴露，并非各方法均未接触过的独立测试。V16 的工程测试暴露披露继续适用。

输入、提示词、冻结协议和最终身份记录随结果保留。本机原始接收包为 `outputs/evidence/comparison/received.tar.gz`，完整历史代码由 `codex/finetune-27b-baseline` 恢复。
