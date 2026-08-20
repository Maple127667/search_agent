# 模块地图与装配规范

## 1. 目录骨架

```text
search_agent/
├─ pyproject.toml                  包、依赖和质量工具配置
├─ search-agent.example.toml       无秘密的运行配置模板
├─ src/search_agent/
│  ├─ domain/                     不可变领域对象与不变量
│  ├─ ports/                      Protocol 与跨边界 DTO
│  ├─ application/                按用例拆分的业务编排
│  ├─ adapters/                   提取器、SQLite、模型、运行时实现
│  ├─ interfaces/                 CLI、HTTP、Web 静态资源、Worker
│  └─ bootstrap/                  配置加载与唯一组合根
├─ tests/
│  ├─ unit/                       与 src 边界对应的单元/契约测试
│  └─ integration/                真实 SQLite 和端到端稳定性链路
└─ docs/                          架构、工程、运行、路线图与决策
```

新增能力必须放入现有边界；只有出现独立业务语言、独立生命周期和明确依赖边界时才能新增顶层
包。禁止用 `utils.py`、`manager.py` 或单个“大服务文件”吸收不相关职责。

## 2. Domain

| 文件 | 核心类型 | 负责的不变量 |
| --- | --- | --- |
| `_validation.py` | `Metadata`、`stable_id`、UTC/比例校验 | 稳定 ID 使用长度前缀输入和 SHA-256 前 24 位 |
| `sources.py` | `Source`、`SourceRevision`、`Snapshot` | 来源/版本身份、UTC 时间、快照每来源单版本 |
| `knowledge.py` | `Locator`、`KnowledgeNode`、`EvidenceView` | 原文定位范围、节点父子与非空文本 |
| `retrieval.py` | `Query`、`RetrievalPlan`、`Candidate`、`Evidence` | 意图、过滤器、路线预算、分数和排名 |
| `answering.py` | `Claim`、`Citation`、`AnswerDraft`、`GateDecision` | 声明唯一、引用覆盖和发布状态 |
| `memory.py` | `MemoryItem`、`RetentionPolicy` | 来源、显著性、衰减、TTL 和 pinned 语义 |

Domain 类型使用 `@dataclass(frozen=True, slots=True)`；构造即验证。无效状态不能先创建再由其他
服务修复。

## 3. Ports

| 文件 | 能力边界 |
| --- | --- |
| `models.py` | `ExtractorPort`、`EmbedderPort`、`RerankerPort`、`LanguageModelPort`、`EntityExtractorPort` |
| `errors.py` | 模型 transport 不可用与 success payload 协议错误的稳定跨层语义 |
| `storage.py` | 按用例拆分的摄取目录、revision 读取、语料浏览，以及快照/索引/记忆/图/发布端口 |
| `ops.py` | UTC 时钟、单调计时器、领域事件和持久任务队列 |
| `dtos.py` | 提取块、Embedding、图边、实体投影、模型消息/响应、事件、任务、来源分页 |

应用服务应依赖最窄端口：摄取使用 `IngestionCatalogPort`，索引和图维护只使用
`RevisionReaderPort`，语料更新/浏览使用 `CorpusCatalogPort`，按 ID 读取节点使用
`KnowledgeCatalogPort`。`SourceCatalogPort` 和 `CatalogPort` 只作为 adapter 完整契约及兼容
表面，不得注入 application service。端口不包含 SQLite SQL、HTTP 状态码或模型品牌。

## 4. Application 用例

每个用例目录采用相同拆分语言：

- `commands.py`：输入命令和不可变参数；
- `results.py`：公开结果与诊断；
- `service.py`：用例编排；
- `errors.py`：该用例可区分的失败语义；
- `policies.py` 或专用算法文件：纯策略和确定性算法；
- `__init__.py`：只导出稳定公共入口。

并非每个目录都强制拥有所有文件，但不能把这些职责重新堆回一个文件。

| 用例 | 入口 | 当前职责 |
| --- | --- | --- |
| `ingestion` | `IngestionService.ingest` | 选择提取器、指纹幂等、规范化、事务提交 |
| `indexing` | `IndexingService.build` | 加载节点、并行建索引、回滚、READY、发布 |
| `corpus` | `CorpusService.update` | 并发摄取一批来源、合并全量最新版本、投递图任务 |
| `retrieval` | `RetrievalService.retrieve` | 分析意图、并发热召回、超时诊断、RRF、图扩展 |
| `evidence` | `EvidenceService.prepare` | 可选重排、阈值、去重、每来源限制、比较覆盖 |
| `answering` | `AnsweringService.generate` | 提示构造、结构解析、一次修复、声明引用门 |
| `querying` | `QueryWorkflow.ask` | 串联检索/证据/回答并记录阶段耗时 |
| `memory` | `MemoryService` | 记住、访问、反馈、提升、遗忘和分页清扫 |
| `graph` | `GraphService.build` | 增量实体投影、复用/剪枝、原子替换图快照 |
| `maintenance` | `MaintenanceService.handle` | 分派 `graph.refresh` 与 `memory.sweep` |
| `evaluation` | `EvaluationRunner.run` | 多次运行、指标计算、质量阈值和报告比较 |

应用内部可以通过公开 `__init__` 导出组合用例，但循环依赖和跨目录读取私有实现是禁止的。

## 5. Adapters

### 5.1 Extraction

`adapters/extraction/` 每种格式一个模块：plain text、Markdown、JSON、DOCX、PDF、Excel。
`archive_safety.py` 是 OOXML 共用的压缩包安全前置检查，`decoding.py` 只负责文本编码与位置。
提取器返回 `ExtractedDocument`，不能直接创建数据库行或调用 Embedding。

### 5.2 Models

| 模块 | 当前实现 |
| --- | --- |
| `transport.py` | `urllib` JSON POST、3 次有界重试、0.25 秒指数退避、协议错误分类 |
| `openai_chat.py` | OpenAI Chat Completions 兼容、三种 structured output 模式 |
| `openai_embeddings.py` | 批量 Embedding、返回数量/索引/维度校验 |
| `tasks.py` | 结构化重排和离线实体抽取；验证 ID 全集、唯一性和分数范围 |

模型名只是配置字符串。任何模型供应商特例必须封装为新 adapter 或 transport 参数，不能渗入
领域和应用层。

### 5.3 SQLite

| 模块 | 当前实现 |
| --- | --- |
| `database.py` | schema、WAL、事务、进程内 `RLock` |
| `catalog.py` | 来源、revision、节点、snapshot 目录 |
| `publication.py` | READY 校验和 active 单点原子切换 |
| `lexical.py` | FTS5 + BM25 |
| `structural.py` | 标题/section path/kind 的确定性扫描评分 |
| `vector.py` | float32 BLOB 与精确 cosine 全扫描 |
| `memory.py` | 记忆表、FTS、游标扫描和一致删除 |
| `graph.py` | 实体投影缓存和 snapshot 级图边替换 |
| `ops.py` | append-only 领域事件和带租约/重试的 job queue |
| `codec.py` | 数据库行与领域对象的唯一编解码位置 |
| `search_support.py` | 候选 hydration、过滤和路内分数归一化 |

SQL 只允许存在于 SQLite adapter；数据库行不能穿过端口边界。

## 6. Interfaces

| 目录/文件 | 当前职责 |
| --- | --- |
| `cli/parser.py` | 声明参数，不执行命令 |
| `cli/dependencies.py` | CLI 可访问的窄用例协议、Worker 和 server runner 投影 |
| `cli/handlers.py` | 文件读取和 application command 映射 |
| `cli/evaluation.py` | 评测 JSON 的边界解析 |
| `http/dependencies.py` | HTTP controller 的窄用例协议和接口专用 policy |
| `http/controller.py` | 鉴权、JSON 校验、状态码映射；只接收窄用例和 HTTP policy |
| `http/server.py` | 标准库 HTTP server、请求体限制和安全响应头 |
| `http/assets.py` | 包内静态资源路由 |
| `http/static/` | 无构建步骤的 HTML、按 tokens/layout/components/views 拆分的 CSS、按功能拆分的 ES modules |
| `workers/runner.py` | reserve → handle → acknowledge/fail；空队列轮询 |
| `serialization.py` | dataclass/枚举/时间到 JSON primitive 的统一转换 |

接口层不得直接拼 SQL、构建图边、选择召回算法或解析模型输出。CLI 进程入口负责把 bootstrap
结果投影为 `CliDependencies`；controller、server 和 handler 不得持有 `ApplicationContainer`
或完整 `AppSettings`。

## 7. Bootstrap 唯一装配

`bootstrap/settings.py` 将 TOML 与环境变量变成不可变设置；`bootstrap/container.py` 是唯一允许
实例化具体 adapter 并决定功能开关的文件。当前装配如下：

| 抽象职责 | 当前实现 |
| --- | --- |
| 所有持久端口 | 同一 `SqliteDatabase` 上的独立 adapter |
| 提取注册表 | Markdown → JSON → DOCX → PDF → Excel → plain text |
| Embedding | `OpenAICompatibleEmbedder` |
| 词法/结构/向量 | `SqliteLexicalIndex` / `SqliteStructuralIndex` / `SqliteVectorIndex` |
| 热召回 | lexical 必选；semantic/structural/memory 按 feature flag |
| 图扩展 | graph flag 开启时装配 `GraphExpander` |
| 重排 | rerank flag 开启时装配 `StructuredModelReranker` |
| 回答 | `OpenAICompatibleChatModel` + parser + claim gate |
| 冷层图 | entity chat model + projection store + `EntityGraphBuilder` |
| 事件/任务 | `SqliteEventBus` / `SqliteJobQueue` |

替换实现时，只新增 adapter、契约测试并修改这一处装配。禁止在 service 内依据配置字符串
`if provider == ...`。

## 8. 扩展接缝

| 需求 | 保持不变 | 新增/替换 |
| --- | --- | --- |
| 新文件格式 | ingestion/normalizer/catalog | 一个 `ExtractorPort` adapter + 注册 + 契约测试 |
| ANN 向量库 | query/evidence/answer | `VectorIndexPort` adapter + bootstrap 装配 |
| 新模型网关 | application/domain | transport/chat/embed adapter |
| OCR | PDF 基础提取器 | 可选 OCR adapter/预处理任务，不阻塞文本 PDF 快路 |
| 新召回算法 | Evidence/Answering | `RecallRoute` 实现、路由策略、融合权重和消融测试 |
| 新持久存储 | 所有应用用例 | 对应窄端口 adapter 和迁移/一致性方案 |
| 新接口 | 核心用例 | 仅输入输出映射和鉴权/限流 |

具体步骤见 [变更手册](../engineering/change-playbook.md)。

## 9. 视觉资产

- [模块结构图 SVG](search-agent-v4-project-structure.svg)
- [模块结构图 PNG](search-agent-v4-project-structure.png)
- [可编辑 Excalidraw](search-agent-v4-project-structure.excalidraw)

视觉资产用于沟通，不是机器事实；当它与本文件或代码冲突时，应更新资产而不是增加第二份
文字解释。
