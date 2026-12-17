# 研究诊断与离线复核

从仓库根目录使用安装了 NumPy 的 Python 运行 `python -B scripts/research/diagnostics/audit_attempt005.py`。本次复核使用 NumPy 2.0.2。脚本核验冻结清单和外部封存结果，按来源配对重采样，并统计两阶段纠正和新增错误。仅读取本地文件，无需 SSH。

需要 `outputs/generalization/panels/external3/gold.jsonl` 和 `outputs/generalization/attempt-005/external3/` 下的 baseline、candidate、candidate_work/stage1。普通克隆不含这些本地材料，可查阅[正式汇总](../../../results/generalization/attempt-005/external.json)和[研究报告](../../../results/research/FINAL_RESEARCH_REPORT.md)。

其余 analyze 与 diag 脚本用于历史开发诊断，部分会调用模型。日常测试不执行这些脚本。

## 第四次提示词版本

第五次在同一份 prompts.py 增加了候选提示。保留的 [差异文件](attempt004.patch) 可在仓库副本中用 `git apply scripts/research/diagnostics/attempt004.patch` 恢复第四次版本。已核对其字节与第四次冻结 SHA-256 一致。当前工作目录保留第五次版本。
