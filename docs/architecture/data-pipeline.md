# 数据、摄取与持久化

## 1. 数据所有权

系统区分三类数据：

| 类别 | 例子 | 是否可从其他数据重建 |
| --- | --- | --- |
| 外部事实源 | 用户本地 DOCX/PDF/XLSX/Markdown 等原文件 | 否；由用户或外部仓库负责保存 |
| 核心记录 | 来源 URI、内容 revision、规范化知识节点、显式记忆 | 节点可由仍可访问的原文件重建；记忆不可随意丢弃 |
| 派生数据 | 快照索引、Embedding、实体投影、图边 | 是；可由核心记录和配置重建 |

SQLite **不保存原文件字节**。CLI 的 `file://` URI 在文件仍存在时可重新读取；Web 上传使用
`browser-upload://` URI，只保存本次字节产生的节点，因此数据库损坏后必须由用户重新上传。
在实现源对象存储前，不能宣称“仅备份 SQLite 即可完整恢复知识库”。

## 2. 来源身份与稳定 ID

`stable_id(prefix, *parts)` 对每个 UTF-8 part 写入 8 字节长度前缀再计算 SHA-256，输出
`<normalized-prefix>_<first-24-hex>`。任何改变 ID 输入的修改都是数据兼容性变更。

| 对象 | 稳定 ID 输入 |
| --- | --- |
| Source | `source`, source kind, URI |
| Revision | `revision`, source ID, fingerprint algorithm, content digest, extractor ID |
| KnowledgeNode | `node`, revision ID, extracted block ordinal, chunk index, chunk text |
| Snapshot | `snapshot`, 排序后的 revision IDs, vector model ID 或 `vector-disabled` |
| Memory | `memory`, kind, provenance, case-folded content |
| Evidence | `evidence`, snapshot ID, query ID, node ID |
| Graph job | `job`, `graph.refresh`, snapshot ID |

内容指纹当前固定为完整字节的 SHA-256。实际幂等查询只使用 source ID + fingerprint，因此
相同 URI、相同字节会返回 `UNCHANGED`，不会重新选择当前提取器。虽然新 revision ID 的计算
包含 extractor ID，数据库唯一约束与查询路径目前仍会阻止“同字节、不同提取器版本”产生新
revision。这是已登记的版本失效债务：仅提升 `extractor_id` **不足以**触发重摄取，修复前改变
提取/规范化行为必须附带显式迁移或重建方案。

## 3. 提取契约

每个 `ExtractorPort`：

1. 用规范化 MIME type 或 URI suffix 判断支持；
2. 接收 `Source` 和不可变 bytes；
3. 返回一个 `ExtractedDocument`，包含 extractor ID、可选标题、按顺序且 ordinal 唯一的 blocks、
   warnings；
4. 每个 block 保留 `NodeKind`、原文、section path 和能可靠获得的位置；
5. 不调用数据库、Embedding 或回答模型，不做事实改写。

### 3.1 当前格式矩阵

| 格式 | 后缀/MIME | 结构与定位 | 当前限制 |
| --- | --- | --- | --- |
| Plain text | `.txt/.csv/.tsv` 与对应 text MIME | 段落、行号、字符区间 | CSV/TSV 当前不是单元格语义解析 |
| Markdown | `.md/.markdown` | 标题层级、段落、列表、表格、代码、行/字符 | 不展开链接目标或嵌入资源 |
| JSON | `.json` | 标量节点和 JSON path section | 不把 schema 语义自动推断成关系 |
| DOCX/DOCM | `.docx/.docm` | 正文顺序、Heading、列表、表格、段落/表格序号 | flow 格式无可靠页码；图片无 OCR |
| PDF | `.pdf` | 每页文本块、页码、页内行号 | 扫描件、复杂布局、密码保护不支持 |
| Excel OOXML | `.xlsx/.xlsm/.xltx/.xltm` | 工作表 section、连续行表格、`Sheet › A1:C5`、公式原文 | 不计算公式；不支持 `.xls` |

Excel 宏不会执行；公式按文本保留。PDF 使用 layout extraction，失败时回退普通文本抽取。DOCX
不得通过猜测或渲染近似值写入页码。

### 3.2 二进制安全上限

| 策略 | 当前默认 |
| --- | ---: |
| OOXML 压缩文件 | 25,000,000 bytes |
| OOXML entries | 10,000 |
| OOXML 总展开大小 | 200,000,000 bytes |
| OOXML 压缩比 | 200:1 |
| DOCX blocks / table cells / chars | 100,000 / 500,000 / 20,000,000 |
| PDF file / pages / chars | 50,000,000 bytes / 2,000 / 20,000,000 |
| Excel sheets / scanned cells / non-empty cells | 256 / 2,000,000 / 500,000 |
| Excel chars / target block chars | 20,000,000 / 1,200 |

OOXML 在进入第三方库前校验 ZIP 结构、必需 member、加密 flag、entry 数、展开大小和压缩比。
提高上限必须有内存/CPU 压测；不得仅为了让单个异常文件通过而移除保护。

## 4. 规范化与分块

`KnowledgeNormalizer` 当前策略：目标 1,000 字符、最大 1,600、重叠 120。小 block 保持完整；
大 block 优先在双换行、中文/英文句末、换行和空格处分界。切块仅去除边界空白，不摘要、不
改写数字、不翻译术语。

向量化以 64 nodes/batch、最大 4 并发调用 `EmbedderPort`；OpenAI-compatible embed adapter
内部按可配置 `embedding_batch_size`（默认 64）分批，并严格验证返回数量、连续 index、model 和
dimensions。`embedding_send_dimensions=false` 只省略请求字段，返回向量仍必须符合配置维度。

每个 `KnowledgeNode` 包含：

- 稳定 `node_id`、`kind`、原文 `text`、全 revision 内 ordinal；
- 最近 section 节点形成的 `parent_id`；
- 首块标题和 extractor/chunk 元数据；
- `Locator(source_id, revision_id, uri, section_path, page/line/char ranges)`。

Excel 用 section path 的第二段表达 cell range；JSON path 也进入 section path。位置只能填写
格式能够可靠给出的字段，未知值保持 `None`。

## 5. Corpus 与快照生命周期

```mermaid
stateDiagram-v2
    [*] --> BUILDING
    BUILDING --> FAILED: "准备/任一索引失败"
    BUILDING --> READY: "全部索引完成"
    READY --> ACTIVE: "原子更新 active pointer"
    ACTIVE --> READY: "新快照成为 active 后旧快照仍保留"
```

`ACTIVE` 不是 `SnapshotState` 枚举值，而是 `active_snapshot` 单行表对一个 READY snapshot 的
引用。当前 `RETIRED` 枚举未被发布流程使用。

`CorpusService.update` 并发摄取请求内来源，然后从 catalog 读取**所有来源的最新 revision**，
构建完整快照。最新 revision 由 `observed_at` 决定，时间相同时以 revision ID 排序消歧。索引
构建会先准备节点和可选向量，再并行写 lexical/structural/vector；任一失败清理该 snapshot 的
派生索引并记录 FAILED。只有 READY 才能发布。

当前没有来源删除/禁用 API。导入过的来源会继续进入后续完整快照，直到实现显式生命周期。
Corpus overview 始终列出每个来源的最新 revision，并单独标记它是否属于 active snapshot；因此
索引失败不会让已经提交的来源在控制台中消失，但未发布来源不能被查询链路读取。

## 6. SQLite 数据布局

### 6.1 来源和节点目录

| 表 | 主键/作用 |
| --- | --- |
| `sources` | `source_id`；URI 唯一、kind/name/media type/metadata |
| `revisions` | `revision_id`；source + fingerprint 唯一、观测时间、字节数、提取器版本 |
| `knowledge_nodes` | `node_id`；revision/source、文本、父子、定位器和 metadata |

`commit_ingestion` 在一个 `BEGIN IMMEDIATE` 事务内 upsert source 并插入 revision/nodes。节点
必须全部指向同一 revision；冲突节点不会覆盖已存在内容。

### 6.2 快照和索引

| 表 | 作用 |
| --- | --- |
| `snapshots` | snapshot 的时间和 `building/ready/failed/retired` 状态 |
| `snapshot_revisions` | snapshot 与 revision 的有序多对多关系 |
| `active_snapshot` | singleton=1 的当前 READY snapshot 指针 |
| `lexical_documents` | FTS5 title/text，snapshot 和 node ID 不分词 |
| `lexical_trigrams` | FTS5 CJK 子串派生视图；与精确词法表同 snapshot/node 集合 |
| `structural_documents` | kind/title/section path 的 snapshot 视图 |
| `vector_snapshots` | 每 snapshot 的 embedding model 和 dimensions |
| `vector_embeddings` | node 的 little-endian float32 BLOB |

### 6.3 记忆、图、事件与任务

| 表 | 作用 |
| --- | --- |
| `memories` / `memory_documents` | 记忆记录及其 FTS5 视图 |
| `entity_projections` | node 文本 digest + extractor 版本对应的实体缓存 |
| `graph_edges` | snapshot 级、可替换的 node-to-node 共享实体边 |
| `domain_events` | 自增 sequence 的 append-only 事件日志 |
| `jobs` | ready/reserved/completed/dead 状态、尝试次数、租约和错误 |

SQLite schema version 当前为 `1`。版本 `0 → 1` 在打开数据库时用一个 `BEGIN IMMEDIATE`
事务重建三个派生 FTS 表：`lexical_documents` 恢复 `unicode61` 精确 token 基线，新增
`lexical_trigrams`，`memory_documents` 恢复 `unicode61`。来源、revision、节点、记忆记录、快照和
active 指针不改变；重复打开幂等。迁移失败会回滚并保留 version 0，下一次打开可重试。

SQLite 启用 foreign keys、WAL、`synchronous=NORMAL`。每个 `SqliteDatabase` 实例用 `RLock`
序列化该进程内连接访问；这不是跨主机锁。

## 7. 一致性与恢复

- 备份必须包含原始文件仓库和 SQLite；浏览器来源另行保留可重新上传的原件；
- 运行时不要把裸复制 WAL 中数据库作为唯一备份，使用 SQLite Online Backup 或停写窗口；
- Embedding model ID 变化会生成新 snapshot；仅维度变化当前不会改变 snapshot ID，必须同时
  使用新 model ID 或显式清理重建，长期修复见路线图；
- 提取器行为变化必须提升 extractor ID，并在当前失效债务修复前提供显式 catalog 迁移/重建；
- FTS、结构、向量和图损坏时应从 catalog/原文件重建，禁止手工修补分数；
- schema 使用 `PRAGMA user_version` 顺序迁移；新增版本必须提供 N-1 升级、空库、重复执行、失败
  回滚测试。版本 1 只迁移可重建 FTS；核心表变化仍必须单独设计无损 backfill 和 downgrade。

未来持久化和来源生命周期工作见 [路线图](../roadmap.md)。

## 8. Schema 重建附录

以下是逻辑列契约；时间为 ISO-8601 text，tuple metadata/string path 为 JSON，布尔值在 SQLite
中为 integer：

| 表 | 列与约束 |
| --- | --- |
| `sources` | `source_id PK`; `uri UNIQUE`; `kind`; `display_name`; `media_type`; `metadata_json` |
| `revisions` | `revision_id PK`; `source_id FK`; `fingerprint_algorithm`; `fingerprint_digest`; `observed_at`; `byte_size`; `extractor_version`; nullable `source_modified_at`; UNIQUE(source, algorithm, digest) |
| `knowledge_nodes` | `node_id PK`; revision/source FKs; `kind/text/ordinal`; nullable `parent_id/title`; `uri`; `section_path_json`; nullable page/line/char bounds; `metadata_json`; UNIQUE(revision, ordinal) |
| `snapshots` | `snapshot_id PK`; `created_at`; `state` |
| `snapshot_revisions` | snapshot/revision FKs; `ordinal`; composite PK(snapshot, revision) |
| `active_snapshot` | `singleton PK CHECK = 1`; `snapshot_id FK` |
| `lexical_documents` | FTS5 `snapshot_id UNINDEXED`; `node_id UNINDEXED`; `title`; `text` |
| `lexical_trigrams` | FTS5 `snapshot_id UNINDEXED`; `node_id UNINDEXED`; `title`; `text`; trigram tokenizer |
| `structural_documents` | `snapshot_id`; `node_id`; `kind`; nullable `title`; `section_path_json`; composite PK(snapshot, node) |
| `vector_snapshots` | `snapshot_id PK`; `model_id`; `dimensions` |
| `vector_embeddings` | snapshot FK with cascade; `node_id`; `values_blob`; composite PK(snapshot, node) |
| `memories` | `memory_id PK`; kind/content/provenance/timestamps; salience/confidence/priority; evidence JSON; nullable expiry; pinned; metadata |
| `memory_documents` | FTS5 `memory_id UNINDEXED`; `content` |
| `entity_projections` | `node_id PK`; `content_digest`; `entities_json`; `extractor_id` |
| `graph_edges` | snapshot/source node/target node/relation composite PK; `weight`; `evidence_ids_json` |
| `domain_events` | autoincrement `sequence PK`; `event_id UNIQUE`; `name`; `occurred_at`; `payload_json` |
| `jobs` | `job_id PK`; `kind`; `payload_json`; `attempts`; `status`; nullable `reserved_at/last_error` |

必要 indexes：nodes `(revision_id, ordinal)`、structural `(snapshot_id)`、graph source/target
`(snapshot_id,node_id)`。vector embeddings 依赖 vector snapshot cascade 删除；其他派生表的清理由
adapter 显式执行，不应假设所有关系都有 FK cascade。
