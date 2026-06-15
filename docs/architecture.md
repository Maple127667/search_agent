# Search Agent 架构文档

本文档面向后续维护者和接入者，说明 Search Agent 的模块边界、数据流、目录结构、API 约定和扩展点。

## 设计目标

Search Agent 的核心目标是建立一个“混合文件库 -> 语义镜像库 -> 多轮证据检索 -> 可引用回答”的系统。

设计原则：

- 解耦：Web 只调用 REST API，不直接依赖 Python 内部函数。
- 可追溯：每条回答都能回到 source path、normalized path、span、chunk。
- 可恢复：归一化失败不应拖垮整个同步；索引可删除后重建。
- 可扩展：文件类型、工具调用、外部聊天适配器、动态根目录都要能继续扩展。
- 源文件只读：问答和检索阶段不修改 source；写入只发生在上传、删除或明确维护命令。
- 偏置知识外置：项目特定知识写入 knowledge area，不硬编码在生产代码中。

## 总体结构

```mermaid
flowchart LR
    User["用户 / 外部适配器"] --> Web["静态 Web 控制台"]
    User --> API["REST API / OpenAPI"]
    Web --> API
    API --> Chat["chat_agent 单聊天入口"]
    API --> Jobs["JobManager 后台任务"]
    API --> Files["文件 API"]
    Chat --> Retrieval["多轮检索与证据读取"]
    Retrieval --> Index["index.sqlite"]
    Retrieval --> Mirror["normalized mirror"]
    Jobs --> Normalizer["normalizer sync"]
    Normalizer --> Mirror
    Normalizer --> Indexer["indexer build_index"]
    Indexer --> Index
    Chat --> Memory["Agent workspace: memory/files/knowledge/secrets/context/logs"]
```

## 代码模块

| 模块 | 职责 |
| --- | --- |
| `src/search_agent/cli.py` | CLI 入口，提供 sync、index、ask、chat、inspect、web、benchmark。 |
| `src/search_agent/normalizer.py` | 文件归一化核心，生成 Markdown 镜像、manifest、attributes、chunks。 |
| `src/search_agent/indexer.py` | 根据 manifest/attributes 重建 SQLite schema 和 FTS。 |
| `src/search_agent/retrieval.py` | 基础 retrieve/ask，负责 FTS + metadata 召回和简单回答。 |
| `src/search_agent/chat_agent.py` | 主 Agent，负责入口分流、多轮工具调用、动态证据覆盖、回答组织。 |
| `src/search_agent/web/app.py` | FastAPI 应用、API schema、配置落盘、上下文数据库、trace 日志、文件接口。 |
| `src/search_agent/web/jobs.py` | 后台任务队列，串行执行写入型任务。 |
| `src/search_agent/web/static/` | 静态 SPA 前端。 |
| `src/search_agent/config.py` | `config.toml` 读写、模型配置、UI 配置、环境变量映射。 |
| `src/search_agent/memory.py` | 普通记忆、Agent 文件、查询扩展知识的保存与索引。 |
| `src/search_agent/secrets.py` | 敏感信息存储、脱敏和高低权限列表。 |
| `src/search_agent/token_usage.py` | LLM token 使用统计。 |
| `src/search_agent/web_search.py` | 可选 WebSearch provider。 |
| `src/search_agent/benchmark.py` | 能力基准测试和测试资料生成。 |
| `src/search_agent/models.py` | Manifest、Attributes、Chunk、EvidenceType 等核心 schema。 |

## 数据目录

推荐只配置一个 `data_root`，后端自动派生其他目录：

```text
data/
  files/                         # 默认源文件根目录
  normalized/                    # 默认镜像根目录
    index.sqlite
    _overview.md
    attributes/
    _agent_workspace/
      memory/
      files/
      knowledge/
      secrets/
      context.sqlite
      logs/
    workspaces/
      <name_hash>/               # 外部动态根目录的独立镜像库
```

当用户在 Web 中切换动态根目录时：

1. `workspace.current_root` 更新为新源目录。
2. 新目录加入 `workspace.roots` 快捷列表。
3. 如果源目录是默认 `data/files/`，normalized root 为 `data/normalized/`。
4. 如果源目录是外部目录，normalized root 派生为 `data/normalized/workspaces/<safe_name>_<hash>/`。
5. 如果勾选自动同步，提交 `sync` job；否则只切换工作区，用户可手动同步或重建索引。

这样可以避免把不同资料库混进同一个索引，也为后续多用户或多工作区拆分留下边界。

## 归一化阶段

入口：

- CLI：`agent-kb sync SOURCE NORMALIZED`
- API：`POST /api/jobs`，`type = "sync"`
- 单文件 API：`POST /api/files/resync`
- 上传 API：`POST /api/uploads` 或 `/api/chat` attachments

核心流程：

1. 扫描 source root，过滤忽略项。
2. 根据 `content_hash`、mtime、LLM 状态判断是否复用已有 manifest。
3. 对需要处理的文件并发归一化。
4. 写入 Markdown 镜像。
5. 写入 `*.manifest.json`。
6. 写入 `attributes/*.attributes.json`。
7. 清理已删除源文件对应的陈旧镜像。
8. 生成 `_overview.md`。
9. 调用 `build_index()` 重建 `index.sqlite`。

### 增量复用

同步不是每次重跑所有文件。已有 manifest 满足以下条件时会复用：

- 源文件大小、mtime、content hash 未变化。
- attributes 和 normalized 文件仍存在。
- LLM 需求未从未启用变成启用。
- failed 文件允许按 `refresh_failed` 策略重试。

因此用户在多个根目录之间切换时，已经归一化过的文件不会反复重归一化；但索引可以被重建，确保 SQLite 与镜像一致。

### 文件类型

归一化支持：

- 文本、Markdown、代码、配置。
- HTML、JSONL、Jupyter Notebook。
- PDF、DOCX/DOC/RTF、PPTX、XLSX/XLS、CSV/TSV。
- 图片、视频、SRT/VTT 字幕。
- ZIP、TAR、TGZ，并可递归读取部分嵌套文档。

### 媒体

图片：

- 不启用 LLM 时生成基础文件描述和 pending/基础 attributes。
- 启用 LLM 时生成中文视觉描述、OCR、objects、visible_text、tags、inferences。

视频：

- 默认每 5 秒抽帧。
- 默认最多 60 帧。
- 默认最多处理前 600 秒。
- attributes 中记录 timeline segments、OCR、tags、摘要。

LLM 失败不会让整个 sync 崩溃。媒体文件会保留基础镜像并标记为 `pending`，错误信息写入 attributes，后续可单文件重试；非媒体的不可恢复解析异常才进入 `failed`。

## 归一化产物 schema

### Manifest

`*.manifest.json` 是文件级清单，字段来自 `models.Manifest`：

```json
{
  "source_path": "docs/example.md",
  "normalized_path": "docs/example.md.md",
  "file_type": "markdown",
  "status": "active",
  "summary": "摘要",
  "tags": ["markdown"],
  "attributes_path": "attributes/docs__example.md.attributes.json",
  "chunk_ids": ["chk_xxx"],
  "size": 1234,
  "mtime_ns": 123456789,
  "content_hash": "...",
  "error": null,
  "updated_at": "2026-06-04T..."
}
```

`status` 可能是：

- `active`：已归一化并可检索。
- `pending`：基础镜像可用，但增强归一化尚未完成。
- `failed`：归一化失败，错误写在 `error`。
- `unsupported`：文件类型暂不支持。

### Attributes

`attributes/*.attributes.json` 是结构化语义数据，字段来自 `models.Attributes`：

```json
{
  "source_path": "docs/example.md",
  "normalized_path": "docs/example.md.md",
  "file_type": "markdown",
  "status": "active",
  "summary": "摘要",
  "tags": ["markdown", "headings"],
  "chunks": [],
  "symbols": [],
  "imports": [],
  "config_keys": [],
  "symbol_details": [],
  "ocr": "",
  "objects": [],
  "visible_text": [],
  "segments": [],
  "inferences": [],
  "model": "",
  "error": null,
  "updated_at": "2026-06-04T..."
}
```

### Chunk

chunk 是回答引用的最小证据单元：

```json
{
  "chunk_id": "chk_xxx",
  "source_path": "docs/example.md",
  "normalized_path": "docs/example.md.md",
  "span": "L1-L20",
  "text": "证据文本",
  "summary": "证据摘要",
  "tags": ["markdown"],
  "evidence_type": "doc"
}
```

`evidence_type` 用来影响排序：

- `runtime_code`
- `memory`
- `test`
- `config`
- `doc`
- `media`
- `data`
- `generic`

## SQLite 索引

`index.sqlite` 由 `indexer.build_index()` 从镜像文件重建。它可以删除后重新生成。

表结构：

| 表 | 说明 |
| --- | --- |
| `files` | 文件级元数据，来自 manifest。 |
| `chunks` | chunk 证据文本。 |
| `fts_chunks` | SQLite FTS5 全文索引。 |
| `symbols` | symbol、import、config_key 和行号。 |
| `tags` | 文件和 chunk 标签。 |
| `citations` | 引用 label。 |

索引构建会处理重复 `chunk_id`：第一个保留原 id，后续冲突项派生稳定 id，避免单个冲突导致整个索引回滚。

## 聊天 Agent

`chat_agent.chat()` 是核心入口。Web、CLI 和外部适配器都应该优先接这个接口。

输入重点：

- `message`：用户最后一条指令。
- `history/context`：最多 8 条上下文，只作为参考。
- `source_root`：可选，用于只读源文件验证。
- `router_client`：负责入口分流、查询规划等。
- `answer_client`：负责自然语言回答。
- `web_search_client`：可选外部 WebSearch。
- `storage_directory`：用户指定或 Web 传入的动态存储目录。

### 第一轮分流

第一轮工具调用固定为 `select_entry`，输出 action：

| action | 说明 |
| --- | --- |
| `conversation` | 普通聊天，直接 LLM 原生问答或 fallback 回复。 |
| `answer` | 文件问答，进入多轮证据检索。 |
| `search` | 只搜索，不组织复杂回答。 |
| `save_memory` | 保存普通记忆。 |
| `save_secret` | 保存敏感信息。 |
| `save_file` | 保存 Agent 文件。 |
| `save_knowledge` | 保存查询扩展知识。 |
| `send_file` | 返回文件位置或文件相关信息。 |

Prompt 工程要求：上下文只是参考，必须服从最后一条用户消息。上下文不足时应主动检索，不能因为历史消息而覆盖当前指令。

### 多轮检索链

文件问答会按动态需求执行工具，而不是固定收集 N 条证据：

1. `analyze_question`：判断任务类型、覆盖模式、是否需要跨文件、是否是具体值问题。
2. `project_map`：读取 files、symbols、tags 的项目地图。
3. `plan_queries`：LLM 规划查询词。
4. `expand_queries`：结合关键词、n-gram、知识区规则、可选 WebSearch。
5. `retrieve`：FTS + metadata 多路召回。
6. `read_mentioned_files`：读取用户明确提到的文件。
7. `list_candidate_files`：列候选文件。
8. `inspect_candidate_files`：检查候选文件结构和属性。
9. `read_file_mirrors`：读取高相关文件的归一化镜像。
10. `aggregate_evidence`：针对计数、周报、清单类问题聚合。
11. `rank_evidence`：按证据类型、路径、内容相关性、collector score 排序。
12. `verify_evidence`：判断证据覆盖是否够，不够由最终回答模型请求工具继续补充。
13. `read_evidence`：读取最终证据。
14. `run_read_only_validation`：可选只读命令验证。
15. `compose_answer`：最终回答，附 citations。

### 动态覆盖判断

系统不应该靠固定证据数量判断“查够了”。当前策略包括：

- 问题分析给出 coverage mode。
- 每个证据收集器给命中打 collector score 和 notes。
- 简单问题优先少量高质量证据。
- 跨文件、汇总、对比、清单类任务要求来源覆盖。
- 具体值问题优先寻找包含数值、色值、路径、函数定义等 concrete value 的证据。
- 证据不足时继续补读候选文件或源文件；仍不足时明确告诉用户。

## Web 层

Web 后端是 FastAPI，静态前端放在 `src/search_agent/web/static/`。

关键约束：

- 前端只调用 `/api/*`。
- 前端不硬编码 token。
- source root 只读。
- normalized root 中只有 `.md`、`.json`、`.txt` 可编辑。
- 请求体不能覆盖服务启动时锁定的路径，动态根目录只通过 `/api/workspace/root` 切换。
- 路径必须经过 `_safe_child()`，防止 `../` 逃逸。

Web UI 的主要区域：

- 聊天主界面：居中对话流，底部输入框，支持附件占位符。
- 右侧文件栏：文件树、状态图标、节点弹窗详情、单文件重归一化。
- 进程中心：底部可拖动气泡，展示回答、同步、索引等任务。
- 设置弹窗：模型配置、主题、WebSearch、API 地址。
- 概览弹窗：workspace 状态、索引统计、token 消耗。

## 会话上下文

上下文不再通过“动态上下文写入接口”隐式追加，而是两个接口：

- `GET /api/context`：查询本地持久化上下文。
- `POST /api/chat`：无状态询问接口，可携带调用方构造的 `context`。

Web 的流程是：

1. 查询当前 session 最近最多 8 条上下文。
2. 拼到 `/api/chat` 请求。
3. 后端执行 Agent。
4. 后端把本轮 user/assistant 写入 `context.sqlite`。

外部聊天软件可以自己捏造上下文列表，也可以先查 `/api/context` 再拼接。

本地数据库：

```text
<normalized_root>/_agent_workspace/context.sqlite
```

包含：

- `chat_sessions`
- `chat_context`

## Agent Workspace

Agent 主动写入的文件集中在 normalized root 下：

```text
_agent_workspace/
  memory/
  files/
  knowledge/
  secrets/
  logs/
  context.sqlite
```

### memory

普通记忆会写成 Markdown，并生成 manifest/attributes，因此可以被检索。

注意：疑似 API Key、token、secret 的内容不允许保存到普通记忆，会要求进入 secrets。

### files

Agent 主动整理的文件，只允许 `.md`、`.json`、`.txt`。这些文件会被索引。

### knowledge

偏置知识和查询扩展规则放这里，不写进代码。

例子：

```json
{
  "query_expansions": [
    {
      "triggers": ["用户自定义术语"],
      "terms": ["user_defined_alias"],
      "note": "用户教过的检索同义词"
    }
  ]
}
```

### secrets

敏感信息保存到：

```text
_agent_workspace/secrets/secrets.json
```

高权限接口返回明文；低权限接口只返回 masked value。

### logs

trace 日志保存聊天请求、工具调用摘要、hits、citations 和错误摘要，方便维护者复盘为什么搜不到。

## Token 统计

LLM 调用通过 usage callback 写入：

```text
_agent_workspace/logs/llm_token_usage.jsonl
```

统计维度：

- 任务类别：`qa`、`normalization`。
- 模型类别：planner、answer、vision 等实际模型名。
- 组合维度：task + model。

`GET /api/stats` 会返回 token usage summary。

## WebSearch

WebSearch 是可选工具，不写入本地镜像和 SQLite。

启用条件：

- 配置中 `web_search.enabled = true`。
- 请求中 `use_web_search = true`。
- 问题不含明显隐私或密钥内容。

使用位置：

- 查询扩展阶段：帮助生成外部同义词、术语、背景词。
- 最终回答阶段：作为外部证据传入 LLM，并以 `web_citations` 展示。

## 安全边界

- `config.toml`、`.env`、`data/`、`.temp/`、SQLite、日志默认不提交。
- Web 默认只监听 `127.0.0.1`。
- 设置 token 后 `/api/*` 都需要 `Authorization: Bearer <token>`。
- source 文件树通过 API 只读。
- 删除文件是明确用户动作，会删除源文件并清理镜像侧车文件。
- normalized 编辑仅限文本格式。
- 普通记忆拒绝疑似 secret。
- 低权限 secret 接口不返回明文。

## 扩展点

### 新文件类型

在 `normalizer.py` 中增加：

1. 扩展名集合。
2. 文件类型识别。
3. Markdown 渲染函数。
4. attributes/chunks 生成。
5. benchmark 和 API capability 覆盖。

### 新检索工具

在 `chat_agent.py` 的工具链中增加：

1. 工具调用记录结构。
2. 查询或读取逻辑。
3. collector score。
4. coverage check 融合。
5. trace compact 规则。

### 新前端或外部聊天接入

推荐只接：

- `GET /api/workspace`
- `GET /api/context`
- `POST /api/chat`
- `POST /api/jobs`
- `GET /api/jobs`
- `GET /api/files/merged-node`

不要依赖 Python 内部函数，也不要直接读写 normalized 内部 sidecar 文件。

### 多用户化

当前还是单工作区服务，但已经避免强耦合：

- `data_root` 可配置。
- `current_root` 和 `roots` 可持久化。
- 外部源目录会派生独立 normalized workspace。
- context、logs、memory、secrets 都在当前 normalized workspace 下。

后续多用户化可以按 user/workspace 拆分：

- 独立 `data_root`。
- 独立 token 或 auth provider。
- 独立 normalized workspace。
- 独立 context/secrets。

## 常见故障排查

### 文件树有文件，但检索不到

检查：

1. `/api/stats` 的 `chunk_count` 是否为 0。
2. 最近 job 是否 failed。
3. `index.sqlite` 是否存在。
4. `manifest_count` 与 `attribute_count` 是否合理。
5. trace logs 中是否显示召回为空。

处理：

```powershell
agent-kb index NORMALIZED
```

或在 Web 的进程中心提交 index job。

### 归一化失败

单文件失败不应该让整个同步失败。查看：

- 文件节点详情中的 manifest/attributes error。
- `/api/jobs/{job_id}`。
- `_agent_workspace/logs/`。

可在文件节点弹窗点击重新归一化。

### 动态根目录切换后没有新文件

如果没有勾选自动同步，需要手动提交 sync job。只重建 index 不会扫描新的 source 文件；index 只根据已有 normalized mirror 重建。

### 中文显示乱码

如果 API 返回正常但 PowerShell 输出乱码，通常是终端编码显示问题。优先用 Python 读取 API 或浏览器查看。

### 问答答非所问

检查 trace：

- 第一轮 `select_entry` 是否分流正确。
- `plan_queries` 是否带入上下文。
- `retrieve` 是否命中正确路径。
- `coverage_check` 是否过早认为证据足够。
- `compose_answer` 是否收到足够 citations。

## 测试策略

核心命令：

```powershell
pytest -q
node --check src/search_agent/web/static/assets/app.js
agent-kb benchmark --json
```

测试应覆盖：

- 归一化产物完整性。
- SQLite 可删除后重建。
- 多文件检索和动态覆盖。
- LLM 不可用时基础同步可用。
- source 只读、normalized 可编辑。
- 路径逃逸拒绝。
- token 权限。
- Web chat 上下文持久化。
- 上传附件与文字一起进入聊天请求。
- 文件状态：已归一化、正在归一化、未归一化、失败。

## 维护建议

- 不要在生产代码中写项目偏置词表。
- 修改归一化 schema 时同步更新 indexer、inspect、Web 节点详情和测试。
- 修改 chat tool loop 时同步更新 trace compact 和前端证据链展示。
- 修改配置项时同步更新 `config.py`、Web 设置弹窗和 README。
- 每次修复“搜不到”问题时，都增加一个不依赖偏置数据的回归测试。
