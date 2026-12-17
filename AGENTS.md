# Agent 工作入口

- 所有项目文件、输出和新工作树均放在 `F:/Personal/Code/A_B/` 内。旧辅助工作树已收拢；成果入口见 [results](results/README.md)，历史分支与恢复点见 [维护说明](docs/maintenance.md)。
- 当前运行层仅保留 NLI、划分与通用评估。先读 [README](README.md) 和 [NLI 方法](docs/methods/nli.md)。不要自动恢复旧实验、训练或监控控制器。
- 默认运行 `.venv/Scripts/python.exe -m pytest -q`，仅使用合成数据与模拟 HTTP。不要为清理或日常测试读取原始全集、原测试题或重新生成历史答案。
- `data/` 与冻结证据保持原字节。`results/main_sources.json`、`results/worktree_sources.json` 记录旧路径、目标和 SHA-256；历史冻结文件中的旧路径通过清单解析，不为通过校验改写哈希。
- SSH 登录先读 [接入说明](docs/access/ssh.md)，使用 `configs/server_ssh_known_hosts` 固定核验公钥；不匹配时先核实原因。
- SSH 密码保存在 `F:/Personal/Code/A_B/.env.ssh.local`，已被 Git 忽略。不要打印密码或将凭据写入受版本管理文件。
- HTTP API 使用不同端口和凭据，见 [模型 API](docs/access/api.md)。
- 重新开展微调前，阅读 [V16 结果](results/finetune/README.md)、协议及测试暴露披露。当前目录不包含训练执行程序，历史程序从保留分支恢复。
