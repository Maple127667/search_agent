# Search Agent V4 运行手册

## 1. 安装与配置

```powershell
python -m pip install -e ".[dev]"
Copy-Item search-agent.example.toml search-agent.toml
```

配置文件不是秘密载体。模型密钥和 HTTP token 只放在环境变量中：

```powershell
$env:SEARCH_AGENT_API_KEY = "..."
$env:SEARCH_AGENT_HTTP_TOKEN = "..."
```

支持以下环境覆盖：

| 变量 | 作用 |
| --- | --- |
| `SEARCH_AGENT_DATABASE_PATH` | SQLite 数据库路径 |
| `SEARCH_AGENT_MODEL_BASE_URL` | OpenAI 兼容 API 根地址 |
| `SEARCH_AGENT_API_KEY` | 模型网关密钥 |
| `SEARCH_AGENT_ANSWER_MODEL` | 回答模型 |
| `SEARCH_AGENT_RERANK_MODEL` | 重排模型 |
| `SEARCH_AGENT_ENTITY_MODEL` | 冷层实体抽取模型 |
| `SEARCH_AGENT_EMBEDDING_MODEL` | Embedding 模型 |
| `SEARCH_AGENT_EMBEDDING_DIMENSIONS` | 向量维度，必须与实际响应一致 |
| `SEARCH_AGENT_STRUCTURED_OUTPUT` | `json_object`、`json_schema` 或 `none` |
| `SEARCH_AGENT_HTTP_HOST` | HTTP 监听地址 |
| `SEARCH_AGENT_HTTP_PORT` | HTTP 端口 |
| `SEARCH_AGENT_HTTP_TOKEN` | Bearer token；非本机监听时必填 |

示例配置见根目录 `search-agent.example.toml`。模型 API 必须兼容 Chat Completions 的
`/chat/completions` 和 Embeddings 的 `/embeddings`；客户端提供超时、可重试状态码退避、响应
结构校验和 Embedding 维度校验。

## 2. CLI

所有命令都接受全局 `--config`，JSON 可用 `--pretty` 格式化。全局参数应放在子命令前：

```powershell
search-agent --config search-agent.toml --pretty ask "保修期是多少？"
```

### 2.1 导入并发布新快照

```powershell
search-agent ingest "knowledge/产品概览.md" "knowledge/维修说明.txt"
```

导入多个路径时先并行读取，然后作为一个语料更新提交。默认会重建包含所有来源最新版本的
完整快照，并在图谱开启时投递一个后台刷新任务。

```powershell
search-agent ingest "knowledge/临时草稿.md" --skip-index
search-agent ingest "knowledge/产品概览.md" --no-graph-job
```

`--skip-index` 只登记来源，不发布快照，通常仅用于诊断。后续正式更新仍会把该来源的最新版本
纳入完整快照。

### 2.2 查询

```powershell
search-agent --pretty ask "A 型与 B 型有什么区别？" --intent compare
search-agent ask "接着上一个问题，限制条件是什么？" --history "用户正在比较 A 型和 B 型"
```

意图值来自领域枚举，包括普通查找、比较和探索等。历史是有界查询上下文，不会自动写入长期
记忆。输出包含状态、答案、证据、原文定位、阶段耗时和降级诊断。

### 2.3 记忆

```powershell
search-agent remember "用户偏好用摄氏度" --kind semantic --confidence 0.95 --pinned
search-agent remember "本次排查目标是风扇噪音" --kind working
search-agent sweep-memory
```

支持 `working`、`episodic`、`semantic` 三层。只有明确需要跨会话保留的信息才应写入长期层；
敏感信息应在进入系统前按业务策略过滤。

### 2.4 运行金标评测

```powershell
search-agent --pretty evaluate "evaluation/manuals-v1.json"
search-agent evaluate "evaluation/manuals-v1.json" --require-pass
```

第二条命令在质量门失败时返回退出码 1，适合 CI。评测会使用当前数据库的 active snapshot 和
当前模型配置；金标里的节点 ID 必须来自同一冻结语料版本。

### 2.5 Worker 与服务

```powershell
search-agent worker --once
search-agent worker --poll-seconds 1.0
search-agent serve
```

Worker 使用租约领取任务；成功后确认，异常则记录失败并允许后续重试。部署时 API 与 Worker
可作为两个进程共享同一个 SQLite 文件，但应保持单机运行，并避免网络文件系统。

服务启动后访问 `http://127.0.0.1:8787/` 即可使用内置 Web 控制台。页面和 API 同源提供，
因此不需要配置 CORS，也没有独立前端服务。浏览器可以：

- 批量导入 DOCX、文本型 PDF、XLSX/XLSM、Markdown、纯文本和 JSON，并原子发布新快照；
- 选择查询意图和证据上限，查看回答声明、证据原文、URI 与精确位置；
- 写入 Working/Episodic/Semantic 记忆或触发记忆清扫；
- 检查服务状态并领取执行一个后台维护任务。

静态资源使用严格 CSP、禁止 iframe 嵌入并关闭 MIME 嗅探。配置了 HTTP token 时，页面本身
仍可加载，但所有 API 操作都需要在左下角输入 token。token 仅保存在当前会话，关闭标签页
后不会持久化。

浏览器单次导入原始文件总大小限制为 20 MB，以给 Base64 与 JSON 封装留出空间；默认服务端
请求体上限为 32 MB。CLI 不受浏览器上限影响，但各二进制提取器仍会执行文件大小、页数、
单元格数和 OOXML 解压膨胀保护。PDF 必须含可提取文本，扫描件需先 OCR；Excel 当前支持
XLSX/XLSM/XLTX/XLTM，不支持旧二进制 `.xls`。

## 3. HTTP API

API 前缀为 `/v1`，请求和响应均为 JSON。若配置了 token，请附加：

```text
Authorization: Bearer <SEARCH_AGENT_HTTP_TOKEN>
```

### 3.1 健康检查

```http
GET /health
```

成功响应为 `200`，用于确认进程和控制器可用，不代表外部模型一定可达。

### 3.2 更新语料

```http
POST /v1/corpus/sources
Content-Type: application/json

{
  "sources": [
    {
      "uri": "kb://manuals/cooling-guide.md",
      "display_name": "Cooling guide",
      "content": "# 散热检查\n先确认进风口没有遮挡。",
      "media_type": "text/markdown"
    }
  ],
  "build_vector": true,
  "activate": true,
  "enqueue_graph": true
}
```

二进制内容可使用 `content_base64`。单请求体默认限制 2 MB，可通过配置缩小，但不能通过 API
动态放大。

### 3.3 查询

```http
POST /v1/query
Content-Type: application/json

{
  "question": "散热异常首先检查什么？",
  "intent": "lookup",
  "history": [],
  "evidence_limit": 8
}
```

回答可能是 `answered` 或安全拒答状态。调用方必须展示返回的来源定位，不应只展示自然语言
答案。

### 3.4 写入记忆与维护

```http
POST /v1/memories
Content-Type: application/json

{
  "content": "用户偏好简洁回答",
  "kind": "semantic",
  "provenance": "user_asserted",
  "salience": 0.8,
  "confidence": 0.95,
  "priority": 1.0,
  "pinned": true
}
```

```http
POST /v1/memory/sweep
POST /v1/worker/run-once
```

最后一个端点适合本地开发；生产环境应运行独立 Worker，不应依赖用户请求触发维护。

## 4. 状态与数据

SQLite 文件同时保存：来源与节点目录、索引快照、FTS5/结构/向量数据、记忆、图谱投影、
事件和任务。原文件不写入镜像目录；目录只保存它们的 URI、内容指纹、版本和规范化派生节点。

备份时：

1. 暂停写入或使用 SQLite Online Backup API/数据库提供的安全备份方式；
2. 同时备份原始文件仓库与 SQLite；
3. 恢复后核对 active snapshot 和来源 URI 是否仍可访问；
4. 必要时从原文件重建派生索引和图谱。

不要在进程运行时直接复制可能处于事务中的主数据库文件作为唯一备份。

## 5. 可观测性与排错

查询响应包含每阶段耗时和召回诊断。优先按以下顺序定位慢请求：

1. query embedding 是否等待远程模型；
2. 哪条召回路线超时或失败；
3. 精确向量扫描是否随节点数线性增长；
4. 重排模型延迟；
5. 回答模型首字和完整生成延迟；
6. 是否错误地在请求路径运行图谱刷新或重新摄取。

常见故障：

| 现象 | 检查项 |
| --- | --- |
| 启动时报密钥为空 | 设置 `SEARCH_AGENT_API_KEY` 或配置的 `api_key_env` |
| Embedding 维度错误 | 配置维度必须与模型实际返回一致，改模型后需重建快照 |
| 查询提示无 active snapshot | 先执行至少一次不带 `--skip-index` 的 ingest |
| 专有编号召回差 | 确认 FTS 路线开启、提取结果未改写编号 |
| 同义问题召回差 | 检查 semantic 开关、Embedding 模型和领域金标集 |
| 图谱没有新数据 | 运行 Worker，检查 `graph.refresh` 任务失败原因 |
| 证据有但拒答 | 检查声明引用结构、比较问题的双来源门槛和最低相关性 |

## 6. 发布与回滚

每个功能模块与测试独立提交。发布前运行全部质量门，并保存评测报告。索引数据采用快照发布，
代码回滚仍通过 Git/部署系统完成；不要手工修改数据库 active 指针作为常规代码回滚手段。

功能开关允许紧急降级：可分别关闭 semantic、structural、memory、graph 和 rerank。关闭模型
重排时仍保留确定性的 RRF、去重与证据门。
