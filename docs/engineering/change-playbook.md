# 变更与重建手册

本手册规定新 Agent 如何安全修改项目。先阅读 `docs/README.md` 指定的全部架构材料，再执行
以下流程；不能通过“先写代码、最后补文档”绕过设计边界。

## 1. 通用工作流

1. **确认事实**：检查目标模块、对应端口、组合根、测试、配置和唯一 owner 文档；
2. **声明状态**：区分 bug、CURRENT 扩展、PLANNED 实现或新架构决策；
3. **定义契约**：先明确输入、输出、不变量、失败语义、幂等、超时、资源上限和回滚；
4. **最小切片**：按 domain → ports/DTO → application → adapter → interface/bootstrap → docs 拆分；
5. **先写/同步测试**：至少复现失败或固定新契约，再实现；
6. **保持装配唯一**：具体类只在 `bootstrap/container.py` 选择；
7. **验证局部**：模块单测 + type/lint；
8. **验证整体**：全量质量门、真实 SQLite 集成、必要的真实格式/模型协议测试；
9. **更新唯一文档**：不要把相同解释复制到 README、架构、运行和路线图；
10. **提交**：一个架构关注点一个 commit，检查无密钥、真实数据和临时文件。

## 2. 添加文件格式

### 必做

1. 在 `adapters/extraction/<format>.py` 实现 `ExtractorPort`；
2. 给 extractor 一个版本化且唯一的 ID，例如 `builtin.epub.v1`；
3. 同时按 MIME 和 suffix 判断，移除 URI query 后再检查 suffix；
4. 返回有序 `ExtractedBlock`，只写可靠位置，不猜页码/行号；
5. 定义文件大小、展开大小、页/记录/字符等上限；压缩格式先做 bomb 检查；
6. 在 extraction `__init__` 导出，在 bootstrap registry 的专用格式区注册；
7. 添加真实最小 fixture、malformed、空内容、安全上限、位置和 registry 集成测试；
8. 更新 `pyproject.toml` runtime/stub 依赖、Web accept/MIME、格式矩阵和运行限制；
9. 使用项目声明的依赖环境跑一次真实文件端到端 smoke。

### 禁止

- 不把整份二进制 Base64 交给回答模型做通用解析；
- 不在提取器中调用数据库、Embedding、OCR 网络服务或发布 snapshot；
- 不为“看起来准确”伪造位置；
- 改变旧格式行为但不提升 extractor ID；
- 用 legacy parser 读取不受支持格式却在 UI 宣称完整支持。

## 3. 替换向量后端

1. 实现 `VectorIndexPort` 的 build/search/drop；保持 snapshot/model/dimensions 校验；
2. 保留 `SqliteVectorIndex` 作为 exact recall 金标准和回退；
3. 在 bootstrap 根据明确配置选择 adapter，application 不变；
4. 用 10k/50k/100k/500k 节点压测 build time、storage、memory、p50/p95 和并发；
5. 对每个规模比较 ANN Recall@k 与 exact cosine；
6. 验证 snapshot 原子可见、删除和模型维度变化的重建；
7. 提供从当前 SQLite vector snapshot 重建而非原地不透明迁移的步骤；
8. 更新 ADR、数据布局、运行配置、备份和 rollback。

默认进入条件：真实语料下 exact semantic route p95 持续超过 150 ms，或内存/读取成本越过
部署预算；仅“向量库更流行”不是理由。

## 4. 增加召回路线或研究方法

1. 定义清晰的 `RetrievalRoute` 语义和 `RecallRoute` 实现；
2. 指定它是热路、条件路还是 Worker 冷层，不能默认塞进所有查询；
3. 输出 Candidate 必须有稳定 rank、`[0,1]` normalized score、真实 EvidenceView；
4. 在 router 中明确意图/feature flag，设置 per-route timeout；
5. 在 RRF 中仅添加有消融依据的权重；
6. route 失败必须只影响自身，除非它是唯一配置热路；
7. 增加契约、超时、重复 rank、错误 route 和降级测试；
8. 用同一金标对比 baseline，满足 decisions 中的进入证据。

HyDE、RAPTOR、ColBERT、社区 GraphRAG 等已有决策见 `architecture/decisions.md`；不得绕过
DEFERRED 状态直接成为默认。

## 5. 更换或增加模型供应商

1. 优先确认是否兼容现有 OpenAI Chat/Embeddings adapter；模型名称通常只需配置；
2. 协议差异放入新 transport/model adapter，不在 service 中检查供应商字符串；
3. 校验 response JSON、content、finish reason、usage、Embedding count/order/dimensions；
4. structured output 分别测试 `json_schema`、`json_object`、`none`，并验证非法 JSON 回退；
5. 设置 timeout、可重试状态、最大 attempts、退避和不可重试错误；
6. 日志/异常不得带 API key 或完整敏感 prompt；
7. 运行 rerank/answer/entity 各职责消融，不因一个模型在回答强就假定它重排也最佳；
8. 更新配置参考和 evaluation target 名称。

## 6. 添加应用用例

1. 在 `application/<use_case>/` 定义 commands/results/errors/service；
2. Domain 只增加跨用例稳定概念，不把请求 DTO 搬入 domain；
3. 缺失能力以最窄 Protocol 加到 ports；至少提供 fake 和一个真实 adapter 测试；
4. service 只编排，不解析 HTTP、读路径、拼 SQL 或读取环境变量；
5. 显式规定事务边界、幂等 key、部分失败、重试和事件；
6. 在 container 装配，再由 CLI/HTTP/Worker 进行薄映射；
7. 单元测试所有分支，集成测试关键持久化/并发行为；
8. 更新模块地图、系统流或运行接口中唯一相关文档。

## 7. 增加 HTTP/CLI 能力

- 先调用已有 application command；若必须在 interface 写业务判断，说明核心用例缺失；
- 输入执行类型、非空、枚举、数字范围、Base64 和总大小校验；
- HTTP 路径置于 `/v1`，定义成功和 4xx/5xx 映射，不暴露内部 exception；
- 任何返回事实的接口必须带来源/版本/Locator，不只返回自然语言；
- 需要公网使用前补齐限流、TLS 终止、审计与内容 ACL；Bearer token 只是当前本地边界；
- Web 控制台使用同源 ES modules 和 CSP，禁止把模型密钥写到 DOM/localStorage/bundle；
- 更新 operations 的唯一接口参考和 interface tests。

## 8. 修改数据库 schema

当前没有 migration runner，因此 schema 改动风险高：

1. 分类为 additive、backfill、breaking；
2. 先写现有数据库 fixture 的升级测试和新库初始化测试；
3. breaking change 必须引入 schema version/migration 机制，不允许只改 `_SCHEMA`；
4. 区分核心记录与可重建派生表；派生表优先 drop/rebuild，核心表必须无损迁移；
5. 描述锁时间、磁盘峰值、失败恢复、备份和 downgrade；
6. 同步 `data-pipeline.md`、operations 备份/升级和 ADR；
7. 不手工修改 active pointer 作为 migration 或 rollback。

## 9. 从空仓库重建架构

按以下顺序可恢复等价系统：

1. 建 Python 3.11 `src` package，配置 pytest/coverage/Ruff/mypy 和 console script；
2. 实现 domain immutable models、validation 与 stable IDs；
3. 定义 ports Protocol 和边界 DTO，不实现基础设施；
4. 逐个实现 ingestion → indexing → corpus → retrieval → evidence → answering → querying；
5. 实现 memory、graph、maintenance、evaluation，并保持它们不污染基础查询；
6. 实现 extraction adapters 和 SQLite schema/adapters；
7. 实现 OpenAI-compatible transport/chat/embed/tasks；
8. 在唯一 container 中装配 feature flags；
9. 加 CLI、HTTP/静态 Web、Worker 和统一序列化；
10. 按测试分层恢复 unit、adapter contract、integration、stability 和 evaluation；
11. 用虚构 DOCX/PDF/XLSX/Markdown/JSON fixture 跑摄取和 Locator；
12. 在接真实模型前先用 deterministic fakes 跑完整引用回答链路。

重建后的行为必须满足 `system.md` 不变量、`data-pipeline.md` ID/schema 语义、
`query-pipeline.md` 路由/门控和 `quality.md` 完成定义。

## 10. 提交建议

大型功能按可独立验证的关注点提交，例如：

```text
feat(domain): add source lifecycle state
feat(storage): persist source lifecycle state
feat(corpus): exclude disabled sources from snapshots
feat(http): expose source disable endpoint
test(integration): cover source disable and snapshot rebuild
docs(architecture): document source lifecycle
```

如果文档是该功能契约的一部分，应随对应实现提交，而不是长期积压到最后。纯文档信息架构
重构可以单独一个 `docs:` 提交，但必须证明没有改变代码行为。
