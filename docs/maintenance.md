# 来源与维护

常规运行层维护 NLI 推理、数据划分和通用评估。第二轮脚本按 round2、general_nli、generalization 和 research 分目录保存，独立诊断脚本见[复核说明](../scripts/research/diagnostics/README.md)。各研究路线的最终成果见 [results](../results/README.md)，旧辅助工作树已收拢，日常使用不依赖它们。

## 历史恢复

| 路线 | 保留分支 | 清理前提交 |
| --- | --- | --- |
| NLI / V1–V15 | `codex/nli` | `ea2e37c7cd3cd827cd7b3b0051ba2dbd1eb53ed5` |
| V16/V17 | `codex/finetune-27b-baseline` | `4accbf6b03ab28a3584e60f2dae8c69cd2e98782` |
| V18 | `codex/fusion-v18` | `014a9838be6e20aa3eee6948ec637bf5f037d979` |
| PJ | `codex/import-pj-materials-20261029` | `8d8c4fb45dcade3443caffa29c28a66e4cf982cb` |

可用 `git show <提交>:<仓库内路径>` 查看旧文件，或 `git archive --format=zip --output=outputs/history-v16.zip 4accbf6` 导出历史版本。恢复代码不等于恢复当时机器环境、远端权重或已删除的探索回执。需要新工作树时必须创建在本仓库 `worktrees/` 内，并重新阅读该版本的规则。

旧 Git bundle 中不被上述分支覆盖的六个检查点已保留为 `refs/archive/pre-cleanup/<完整提交号>`；删除的是重复备份文件，没有重写历史。

## 冻结证据与路径

[主线清单](../results/main_sources.json)使用 `source_path` / `target_path`，[辅助路线清单](../results/worktree_sources.json)使用 `old_path` / `new_path`；每项记录SHA-256、来源提交及是否曾被Git跟踪。归档成员另记录 `archive_member`。原始冻结JSON、CSV及报告保持原字节，旧路径通过这些映射查询，不修改旧哈希来适应新代码。

标记 `source_git_tracked=false` 的原始回执及权重是本地独有成果；清单里的提交号标识来源工作区，不能用于从Git恢复这些文件。`outputs/evidence/` 与 `outputs/models/` 被Git忽略，应随本机项目数据备份，普通克隆不包含它们。

当前README与导航描述保留范围；历史审计文件可能覆盖全轮探索，不能据此声称当前精简包仍可复算已删除的全部历史调用。各路线当前README列出最终证据入口。

## 日常维护

- 新推理输出放入 `outputs/runs/<运行名>/`；每个目录绑定输入和方法身份，不覆盖不匹配的旧运行。
- 默认 `.venv/Scripts/python.exe -m pytest -q` 只使用合成数据和模拟HTTP；原始全集/测试文件不作为日常工程测试输入。
- `scripts/split_dataset.py --check` 是显式数据维护命令，会读取封存数据，本次整理没有运行它。
- 新增成果应保留结果、配置、必要预测与回执来源；临时探针、状态日志和编译缓存不纳入Git。
- 不提交凭据、权重或原始回执。模型API和SSH使用不同凭据，分别见[API](access/api.md)和[SSH](access/ssh.md)。
- `docs/presentation/beamer/generate_assets.py --check` 可核对汇报来源哈希与预测统计，不重生成图表或调用模型。

11 月整理的体积变化、保留范围和验证结果见[清理验收记录](../results/cleanup_report.json)。
