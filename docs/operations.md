# 运行与接口参考

本文件只描述 **CURRENT** 的安装、配置、命令、HTTP 和运维行为。架构理由见 `architecture/`，
未来能力见 `roadmap.md`。

## 1. 安装

要求 Python 3.11+。在仓库根目录：

```powershell
python -m pip install -e ".[dev]"
Copy-Item search-agent.example.toml search-agent.toml
$env:SEARCH_AGENT_API_KEY = "your-model-gateway-key"
```

Runtime dependencies：`python-docx>=1.2,<2`、`pypdf>=6.10,<7`、`openpyxl>=3.1.5,<4`。
Dev extra 包含 pytest/coverage、Ruff、strict mypy 和 openpyxl stubs。

## 2. 配置

TOML 不保存秘密。完整模板为根目录 `search-agent.example.toml`。

模板中的 `https://models.example/v1` 是故意不可用的占位地址，不是可运行模型服务。首次运行前
必须复制为未跟踪的 `search-agent.toml` 并配置真实网关，或通过环境变量覆盖；不要为了让示例
启动而把真实密钥写回模板。

| Section.key | 默认/模板值 | 语义 |
| --- | --- | --- |
| `storage.database_path` | `data/search-agent.sqlite` | SQLite 文件 |
| `models.base_url` | 必填 | OpenAI-compatible API 根 URL |
| `models.api_key_env` | `SEARCH_AGENT_API_KEY` | 读取密钥的环境变量名 |
| `models.answer_model` | `chat-fast` | 回答模型 |
| `models.rerank_model` | `chat-fast` | 在线结构化重排模型 |
| `models.entity_model` | `reasoner` | Worker 冷层实体模型 |
| `models.embedding_model` | `ali-text-embedding-v4` | 文档/查询 Embedding 模型 |
| `models.embedding_dimensions` | `1024` | 必须和返回向量一致 |
| `models.embedding_send_dimensions` | `true` | 是否向网关发送 `dimensions`；不支持该参数的代理设为 `false` |
| `models.embedding_batch_size` | `64` | 单个 Embedding 请求最多 texts；受上游 64-node batch 上限约束 |
| `models.structured_output` | `json_object` | `json_schema/json_object/none` |
| `models.timeout_seconds` | `30` | 每次模型 HTTP attempt timeout |
| `features.semantic` | `true` | 建/查向量索引 |
| `features.structural` | `true` | 结构召回 |
| `features.memory` | `true` | 按需记忆召回 |
| `features.graph` | `true` | 图服务、任务和按意图扩展 |
| `features.rerank` | `true` | 模型重排；关闭后保留 RRF |
| `retrieval.per_route_limit` | `24` | 每 route 最大候选 |
| `retrieval.final_limit` | `10` | RRF 最终候选 |
| `retrieval.max_latency_ms` | `2000` | 每 route deadline |
| `server.host` | `127.0.0.1` | HTTP bind host |
| `server.port` | `8787` | HTTP port |
| `server.max_body_bytes` | `32000000` | HTTP request body 上限 |

### 2.1 环境变量覆盖

| 变量 | 覆盖项 |
| --- | --- |
| `SEARCH_AGENT_DATABASE_PATH` | database path |
| `SEARCH_AGENT_MODEL_BASE_URL` | model base URL |
| `SEARCH_AGENT_API_KEY` | 优先于 `api_key_env` 指向的值 |
| `SEARCH_AGENT_ANSWER_MODEL` | answer model |
| `SEARCH_AGENT_RERANK_MODEL` | rerank model |
| `SEARCH_AGENT_ENTITY_MODEL` | entity model |
| `SEARCH_AGENT_EMBEDDING_MODEL` | embedding model |
| `SEARCH_AGENT_EMBEDDING_DIMENSIONS` | dimensions，必须是整数 |
| `SEARCH_AGENT_EMBEDDING_SEND_DIMENSIONS` | 是否发送 dimensions；接受 true/false、1/0、yes/no、on/off |
| `SEARCH_AGENT_EMBEDDING_BATCH_SIZE` | embedding request batch size，正整数 |
| `SEARCH_AGENT_STRUCTURED_OUTPUT` | structured output mode |
| `SEARCH_AGENT_HTTP_HOST` | bind host |
| `SEARCH_AGENT_HTTP_PORT` | port，必须是整数 |
| `SEARCH_AGENT_HTTP_TOKEN` | HTTP Bearer token；非 loopback 必填 |

`timeout_seconds` 和 `max_body_bytes` 当前没有环境覆盖。配置对象 repr 隐藏 model key 和 HTTP
token。模型端点必须提供 `<base_url>/chat/completions` 与 `<base_url>/embeddings`。

## 3. 支持格式

| 格式 | CLI/API | Browser chooser | 备注 |
| --- | --- | --- | --- |
| `.txt` | 是 | 是 | 按纯文本段落 |
| `.csv/.tsv` | 是 | 未列入 chooser；可拖放 | 当前仍按纯文本段落，不解析单元格 |
| `.md/.markdown` | 是 | 是 | 保留 heading/list/table/code |
| `.json` | 是 | 是 | 保留 JSON path |
| `.docx/.docm` | 是 | 是 | 图片无 OCR、无伪页码 |
| `.pdf` | 是 | 是 | 需要文本层；扫描件先 OCR |
| `.xlsx/.xlsm/.xltx/.xltm` | 是 | 是 | 保留公式文本和 cell range |
| `.xls` | 否 | 否 | legacy 二进制格式尚未实现 |

Web 单次选择的原文件总大小限制 20 MB，为 Base64/JSON 预留空间；HTTP 总请求体默认 32 MB。
CLI 没有这两个封装限制，但各提取器仍执行格式安全上限。

## 4. CLI

全局参数必须放在子命令前：

```powershell
search-agent --config search-agent.toml --pretty <command>
```

### 4.1 摄取与发布

```powershell
search-agent ingest "knowledge/example-guide.docx" "knowledge/example-table.xlsx"
search-agent ingest "knowledge/draft.md" --skip-index
search-agent ingest "knowledge/example.pdf" --no-graph-job
```

路径会去重、解析为绝对 `file://` URI 并并发读 bytes。默认摄取后基于**目录中所有来源的最新
revision**构建并发布完整 snapshot；semantic flag 开启时构建向量；graph flag 开启且未传
`--no-graph-job` 时投递 `graph.refresh`。

`--skip-index` 只提交 source/revision/nodes，不发布新 snapshot。之后任意正常 ingest 会把它的
最新 revision 纳入完整 snapshot。

### 4.2 查询

```powershell
search-agent --pretty ask "示例设备过热后先检查什么？"
search-agent ask "A 型和 B 型有什么区别？" --intent compare --evidence-limit 8
search-agent ask "它还有什么例外？" --history "用户正在比较 A 型与 B 型"
```

`--intent` 可选 `lookup/explain/summarize/compare/enumerate`；`--history` 可重复。输出包含完整
retrieval、prepared evidence、answer、Locator、route diagnostics 和 stage timing。

### 4.3 记忆

```powershell
search-agent remember "用户偏好摄氏度" --kind semantic --confidence 0.95 --pinned
search-agent remember "本轮目标是排查风扇" --kind working --salience 0.8
search-agent sweep-memory
```

`--kind` 为 `working/episodic/semantic`，默认 episodic；`--provenance` 默认 `user_asserted`，还可
选 `observed/derived/imported`。CLI 当前公开 salience、confidence、priority 和 pinned，不公开
自定义 TTL、反馈、访问和 promotion。

### 4.4 评测

```powershell
search-agent --pretty evaluate "evaluation/manuals-v1.json"
search-agent evaluate "evaluation/manuals-v1.json" --require-pass
```

`--require-pass` 在评测门失败时进程退出 1。suite 必须使用当前 active snapshot 的 node IDs；
格式和质量门见 [代码质量](engineering/quality.md)。仓库当前没有真实业务冻结 suite。

### 4.5 Worker 和 HTTP

```powershell
search-agent worker --once
search-agent worker --poll-seconds 1.0
search-agent serve
```

Worker job 最多尝试 3 次，reservation 5 分钟过期后可重新领取；失败到上限进入 `dead`，记录
的错误截断为 1,000 字符。当前 job kinds 是 `graph.refresh` 和 `memory.sweep`，但正常 corpus
update 只自动投递 graph refresh。

## 5. Web 控制台

运行 `search-agent serve` 后打开 `http://127.0.0.1:8787/`。页面和 API 同源，不需要 Node.js
build 或 CORS。控制台是对话优先的聊天界面：首页为对话视图，左侧栏管理历史对话（保存在浏览器
`localStorage`），回答中的 `[n]` 引用标记可展开对应证据卡片（来源 URI、页/行/章节定位和原文）。
侧栏底部的知识库、记忆、系统是次要视图，仍支持浏览已提取来源及其发布状态、文件批量导入、
显式记忆、记忆清扫和执行一次 Worker。

HTTP token 只存浏览器 `sessionStorage`，关闭 tab 后消失；模型 API key 不进入浏览器。页面使用
严格 CSP、`X-Content-Type-Options: nosniff` 并禁止 iframe。服务更新后若页面仍显示旧格式，
刷新或强制刷新浏览器。

## 6. HTTP API

API prefix 为 `/v1`，请求/响应是 JSON。配置 token 后所有 controller API 和 `/health` 需要：

```text
Authorization: Bearer <SEARCH_AGENT_HTTP_TOKEN>
```

静态页面与 assets 可在未鉴权时加载。

### 6.1 Health

```http
GET /health
```

`200 {"status":"ok"}` 只证明进程/controller 可用，不探测模型网关或 active snapshot。

### 6.2 Corpus update

```http
POST /v1/corpus/sources
Content-Type: application/json

{
  "sources": [
    {
      "uri": "kb://examples/recovery.md",
      "display_name": "Recovery example",
      "media_type": "text/markdown",
      "kind": "uri",
      "content": "# Recovery\nKeep two verified backups.",
      "metadata": {"tags": "operations,example"}
    }
  ],
  "build_vector": true,
  "activate": true,
  "enqueue_graph": true
}
```

二进制使用 `content_base64` 代替 `content`。`sources` 必须非空且 URI 唯一；source kind 可选
`file/uri/note/conversation`，API 默认 `uri`。成功返回 `ingestions`、`index` 和可选
`graph_job_id`。

### 6.3 Query

```http
POST /v1/query
Content-Type: application/json

{
  "question": "恢复演练多久执行一次？",
  "intent": "lookup",
  "history": [],
  "evidence_limit": 8
}
```

没有 active snapshot 返回 409。模型网关在 adapter 的有界重试后仍传输失败返回 502，不进入
回答格式修复。回答状态见 query pipeline；调用方
必须展示 evidence 与 Locator，不能只展示 answer text。

### 6.4 Memory

```http
POST /v1/memories
Content-Type: application/json

{
  "content": "用户偏好简洁回答",
  "kind": "semantic",
  "provenance": "user_asserted",
  "salience": 0.8,
  "confidence": 0.95,
  "priority_weight": 1.0,
  "pinned": true
}
```

```http
POST /v1/memory/sweep
POST /v1/worker/run-once
```

后两者 body 可为 `{}`。生产运行独立 Worker，不依赖用户请求触发维护。

### 6.5 Corpus overview

```http
GET /v1/corpus/overview?offset=0&limit=100
Authorization: Bearer <api_token>
```

只读端点，返回所有来源最新 revision 的聚合清单，供 Web 控制台和运维工具浏览。无请求体。
`is_published` 表示该条最新 revision 是否属于当前 active snapshot；因此索引失败或还没有 active
snapshot 时，已经提取的来源仍然可见，但必须显示为“未发布/不可检索”。响应：

```json
{
  "active_snapshot_id": "snapshot_xxx",
  "total_sources": 11,
  "total_nodes": 1311,
  "offset": 0,
  "limit": 100,
  "returned_sources": 11,
  "next_offset": null,
  "sources": [
    {
      "display_name": "roadmap.md",
      "uri": "file:///...",
        "media_type": "text/markdown",
        "node_count": 125,
        "latest_observed_at": "2026-08-12T07:05:57.909627+00:00",
        "is_published": true
    }
  ]
}
```

结果每个来源只统计最新 revision，不累计历史版本；同名但 URI 不同的来源保持独立。`sources`
按 `display_name`、URI、source ID 稳定排序，每项包含节点数、观测时间和发布状态。默认每页 100，
`limit` 范围 1–500；还有下一页时返回 `next_offset`。只有目录本身为空时才返回
`total_sources: 0` 和 `sources: []`；没有 active snapshot 不会隐藏已提取来源。鉴权与其它端点
一致（本机无 token 时可省略 `Authorization`）。

### 6.6 错误映射

| HTTP | 语义 |
| ---: | --- |
| 400 | JSON 语法非法 |
| 401 | token 缺失或错误 |
| 404 | route/method 不存在 |
| 409 | 没有 active snapshot |
| 413 | server 在读取前拒绝超大 body |
| 422 | 类型、枚举、Base64、命令或提取输入非法 |
| 502 | 模型 transport 在有界重试后仍失败；协议/格式错误由回答门修复或拒答 |
| 500 | 其他 RuntimeError，以通用消息隐藏内部细节 |

## 7. 备份、恢复与升级

SQLite 同时保存目录、节点、snapshot/index、记忆、图、事件和 jobs，但不保存原文件 bytes。

备份：

1. 暂停写入，或使用 SQLite Online Backup API；
2. 同时备份原始文件仓库和 SQLite；
3. 单独保存浏览器来源的原件，否则不能由 `browser-upload://` URI恢复；
4. 记录代码版本、配置中的 model IDs/dimensions 和 active snapshot ID；
5. 验证备份可在隔离路径打开并读取 active snapshot。

恢复后检查 URI 可访问性、snapshot state、vector model/dimensions、jobs 中 reserved 租约和模型
网关。打开数据库会按 `PRAGMA user_version` 顺序迁移；当前版本 1 会事务重建派生 FTS，迁移时
需要与现有 FTS 近似的临时磁盘空间和短暂独占写锁。升级前仍应备份；失败时事务回滚并保持旧
version。回滚到版本 0 代码时，额外的 `lexical_trigrams` 表可保留，旧代码继续读取
`lexical_documents`，不得手工修改 active pointer。

## 8. 可观测性和排错

查询响应包含 route 状态/候选数/耗时、rerank error、evidence 过滤计数、回答 attempts/token 和
阶段总耗时。当前没有 Prometheus/OpenTelemetry exporter，生产指标需后续 adapter。

| 现象 | 先检查 |
| --- | --- |
| 启动提示 api key | 环境变量或 `api_key_env` 指向值是否存在 |
| 页面 `Failed to fetch` | 8787 listener、`/health`、进程配置和浏览器刷新 |
| 无 active snapshot | 先看最新 snapshot 是否 `FAILED`；确认模型网关后再运行不带 `--skip-index` 的 ingest |
| 来源已提取但全部“未发布” | semantic 开启时先生成全部 Embedding；占位/不可达网关会在本地 FTS 写入前使快照失败。配置真实网关，或明确关闭 semantic 发布词法+结构快照 |
| 422 unsupported source | MIME/suffix、格式矩阵、是否扫描/损坏/加密 |
| PDF 无文本 | 先 OCR；基础 adapter 不做 OCR |
| Embedding dimension mismatch | 配置与响应维度一致后重建 snapshot |
| 精确编号召回差 | lexical route、提取是否保留编号、query token |
| 同义召回差 | semantic flag、网关、embedding model 和领域金标 |
| compare 一直证据不足 | 是否至少两个非 memory source 达到 0.12 |
| graph 无结果 | Worker 是否执行、job 状态、实体 model 输出和 snapshot ID |
| evidence 有但 refused | claim JSON、未知 citation、无引用 claim、非逐字 quote |
| 查询很慢 | query embedding → route diagnostics → vector scan → rerank → answer |

## 9. 部署安全边界

默认只监听 loopback。要绑定其他地址，必须设置 HTTP token，并在可信反向代理后提供 TLS、限流
和访问日志。当前 token 是单一共享 secret，不是用户身份系统；当前数据库也没有 tenant/ACL。
在实现内容级授权前，不得把多用户敏感知识库直接暴露到不可信网络。
