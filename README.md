# A/B 对抗事实核查

根据英文 `evidence` 判断 `claim`，输出 `SUPPORTS`、`REFUTES` 或 `NOT ENOUGH INFO`。当前可运行方法为 **Qwen-27B 非思考模式的单次通用 NLI**，不训练模型权重。

## 最新研究结果

[12 月 17 日工作报告](results/research/FINAL_RESEARCH_REPORT.md) · [验收协议](results/generalization/PROTOCOL.md) · [第五次验收](results/generalization/attempt-005/) · [离线复核](scripts/research/diagnostics/README.md)

BFGV-v3 在固定 27B BF16 权重下通过三项验收。全集复测准确率 93.69%，组外留出 93.42%。外部两来源等权宏 F1 提高 0.0157，配对区间跨零。下方快速开始运行单次 NLI。两阶段研究实现位于 `scripts/research/`，依赖独立的服务与本地材料。

[最终成果](results/README.md) · [方法说明](docs/methods/nli.md) · [11 月汇报](docs/presentation/README.md) · [文档索引](docs/README.md)

## 目录

| 目录 | 内容 |
| --- | --- |
| `src/ab_factcheck/` | NLI 推理、HTTP 客户端、数据划分和评估工具 |
| `configs/` | 当前方法、划分参数和 SSH 主机公钥 |
| `data/` | 原始数据与冻结开发/测试划分 |
| `results/` | NLI、受控比较、微调、统一比较、融合、PJ 的最终成果与来源清单 |
| `docs/` | 使用说明、参考材料、最终 PDF 和图表源码 |
| `scripts/`、`tests/` | 数据维护、分轮研究脚本与离线测试 |
| `outputs/evidence/` | 仅本机保留的最终原始回执，Git 忽略 |
| `outputs/models/` | 仅本机保留的三个最终 LoRA 适配器，Git 忽略 |

## 快速开始

需要 Python 3.10+。在仓库根目录安装：

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.venv\Scripts\python.exe -m pip install --no-deps -e .
.venv\Scripts\python.exe -m pytest -q
```

输入为 JSONL，每行包含字符串 `claim` 和 `evidence`。其他字段不传给模型。例如：

```json
{"claim":"The box contains three red cubes.","evidence":"The box contains exactly three red cubes."}
```

先使用自己的输入生成请求，确认内容；`--dry-run` 不访问服务器或读取 API 凭据：

```powershell
.venv\Scripts\python.exe -m ab_factcheck.cli predict --input input.jsonl --output outputs/runs/example --dry-run
# 配置 API 凭据后，使用相同输入和目录执行
.venv\Scripts\python.exe -m ab_factcheck.cli predict --input input.jsonl --output outputs/runs/example
```

认证及连接参数见 [服务器 API](docs/access/api.md)。收到的无效输出记为 `INVALID`，不通过重新生成替换答案；输出目录内的回执用于复用与中断保护。

## 数据与结果边界

基础集与挑战集分别评估，按完整组划分开发/测试数据。模型只接收 `claim/evidence`，不接收标签或管理字段。默认测试只使用合成数据及模拟 HTTP，不访问服务器或封存题集。[数据说明](docs/data.md)记录划分参数和维护命令。

NLI V13 是独立开发组确认；V15 是受控合成评估；V16–V18 使用历史开发数据；PJ 是包含原测试样本的全量开发评估。它们不能混合为一个独立测试成绩。

微调、融合和 PJ 的旧训练/运行程序通过保留的 Git 分支恢复，当前工作目录只保留最终成果和必要证据。恢复点、回执保留范围及维护约定见 [维护说明](docs/maintenance.md)。
