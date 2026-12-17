# 模型 HTTP API

| 参数 | 值 |
| --- | --- |
| Base URL | `http://10.176.30.103:20027/v1` |
| 模型 | `qwen38-27b` |
| 接口 | `POST /v1/chat/completions` |
| 认证 | `Authorization: Bearer <API Key>` |

客户端 `ab_factcheck.intranet_client` 使用直接连接，不继承系统代理，不跟随重定向。正式 NLI 参数由 [配置](../../configs/methods/nli.json) 固定；不要把连通性示例的 token 上限当作正式协议。

读取凭据的顺序为进程变量 `QWEN_API_KEY`、`QWEN_API_KEY_FILE` 指定文件、以下已有本机文件：

```text
C:/Users/hp/Documents/WeChat Files/wxid_f369scgx0twr12/FileStorage/File/2026-10/key.txt
```

文件为单行 Key，按 UTF-8（兼容 BOM）读取。其他机器可设置：

```powershell
$env:QWEN_API_KEY_FILE = 'C:\path\to\key.txt'
```

不要将凭据、认证头写入回执或 Git。`--dry-run` 不读取凭据或访问服务器，实际推理见 [快速开始](../../README.md#快速开始)。

请求先记录运行身份，再保存不可变响应；相同输入可复用已接收回执，不同请求不能覆盖。连接建立前的确定性失败允许有限重试，发送后结果不明确的故障保留中断记录并停止，避免重复计费或重复抽取答案。收到的无效答案计为 INVALID。

401 检查凭据；连接失败检查内网和端口；模型不匹配或检测到思考输出的回答记为 INVALID 并保留回执；出现此类情况应检查服务状态。不要通过放宽固定协议掩盖服务变化。

服务曾于 2026-10-29 验证可用，本次仓库整理没有重新连接服务器。SSH 使用不同端口和密码，见 [SSH 说明](ssh.md)。
