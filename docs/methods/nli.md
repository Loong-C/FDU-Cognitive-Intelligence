# 单次通用 NLI

将 evidence 作为前提 E、claim 作为假设 C，判断逻辑关系并映射为事实核查标签：

| 关系 | 标签 | 含义 |
| --- | --- | --- |
| ENTAILMENT | SUPPORTS | E 蕴含 C |
| CONTRADICTION | REFUTES | E 蕴含 C 的否定 |
| NEUTRAL | NOT ENOUGH INFO | 两种蕴含均不能确定 |

证据是当前可用的全部信息，不代表完整世界；不使用外部事实或题目标签。此方法是语言模型的关系判断，不是形式证明器。

完整提示词、schema 和请求参数保存在 [当前配置](../../configs/methods/nli.json)。固定 `qwen38-27b`、温度 0、seed 42、`max_tokens=512`、非流式及 `enable_thinking=false`，每题一次调用。JSON 输出包含简短 justification 和 relation。

CLI 用法见 [项目首页](../../README.md#快速开始)。Python 接口为 `ab_factcheck.nli.build_request(claim=..., evidence=...)` 与 `parse_response(record)`。收到的截断、非法 JSON/schema、非法关系或不满足非思考约束的输出记为 INVALID，不重抽答案。请求、回执与运行身份保存在调用者指定的输出目录。

## 支持结论的结果

[V11](../../results/nli/v11/RESULTS.md)、[V12](../../results/nli/v12/RESULTS.md)、[V13](../../results/nli/v13/RESULTS.md) 分别使用独立开发组确认，不拼接结果重新选择显著性门槛。V11、V12 没有通过各自事前检验。

V13 基础集为 109/120 → 116/120，挑战集为 134/236 → 161/236；挑战单侧组置换 p≈0.0000124，通过事前 alpha=0.00625。基础 NEI 召回下降 2.17 pp、挑战 REFUTES 召回下降 2.78 pp，仍在预定 5 pp 限制内。确认中 3 个无效 NLI 输出仍计为错误。

这是独立开发确认，不是测试集成绩或总体非劣效证明；挑战新确认不含 SETCLOSE。收益归于完整 NLI 表述与输出协议，未通过逐因素消融证明某一句提示词或字段顺序的因果作用。

当前保留包覆盖 V11–V13 的最终确认与 V15 最终比较。更早探索、失败方向和全轮成本见 Git 历史，不能声称当前目录仍支持所有历史调用的完整复算。[来源与恢复方式](../maintenance.md)
