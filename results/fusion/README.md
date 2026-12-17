# V18：一天版最终成果

[最终分析](ASSESSMENT.md) · [一天版修订](QUICK24_AMENDMENT.md) · [开发比较结果](evaluation/RESULTS.md) · [验证结果](validation/RESULTS.md) · [修正与损害](corrections_and_harms.csv)

一天版完成9次训练、35×259验证和13×261开发比较。新蒸馏方法没有达到事前成功标准；原62配置研究的延期部分未完成。

挑战准确率最高的参照为原LoRA，但它也未通过全部类别召回约束。按冻结规则正式退回原模型A0，不按开发成绩另选种子或放宽阈值。历史开发数据上的差异不能解释为独立泛化结论。

保留最终协议、提示词、排程、输入、审核结论及验证/比较结果。本机最终接收包为 `outputs/evidence/fusion/received.tar.gz`，不再保留重复展开文件或旧控制器。完整旧运行程序由 `codex/fusion-v18` 恢复。

原分析里的历史绝对链接由以下入口替代：[验证审计](validation/audit.json)、[开发比较审计](evaluation/audit.json)、[冻结推荐](evaluation/recommended_method.json)、[本轮成本](costs.json)、[历史成本](historical_costs.json)、[审核歧义](REVIEW_AMBIGUITIES.json)。原报告保持原字节，来源路径可在总来源清单查询。
