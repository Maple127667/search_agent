# 演进路线图

路线图只记录尚未完成的工作，不复述 CURRENT 行为。优先级仍是准确度 → 一致性/安全 → 速度 →
成本。没有进入条件和验收指标的想法不进入实现队列。

## 1. 目标形态

```mermaid
flowchart LR
    SRC["文件 / 连接器 / 显式记忆"] --> REG["来源注册与生命周期"]
    REG --> OBJ["可选原件对象存储"]
    REG --> EX["可插拔解析 + OCR"]
    EX --> CAT["版本化知识目录"]
    CAT --> IDX["增量 immutable indexes"]
    IDX --> HOT["Lexical + ANN + Structure + Memory"]
    CAT --> COLD["Entity graph / optional hierarchy"]
    HOT --> EV["Evidence policy + ACL"]
    COLD --> EV
    EV --> ANS["Cited answer / refusal"]
    OBS["Evaluation + tracing + feedback"] --> REG
    OBS --> HOT
    OBS --> EV
```

目标仍是模块化单体优先。只有多租户隔离、独立伸缩、跨主机高可用或组织边界成为真实需求，
才评估拆服务。

## 2. P0：先补事实与恢复能力

### R0-1 冻结业务金标集

- **状态**：PLANNED
- **进入条件**：获得代表性真实/脱敏 corpus 与查询分布；
- **工作**：按 quality 分类建立 node-level relevance、answerability、expected terms、latency budget；
- **完成**：每类至少 20–50 题，固定 snapshot，可重复跑 baseline，报告按模型/route/version 归档；
- **原因**：在此之前不得宣称某模型/GraphRAG/新检索方案“更好”。

### R0-2 来源生命周期和浏览器原件恢复

- **状态**：PLANNED
- **当前问题**：没有 disable/delete；浏览器上传 bytes 不持久化；所有历史来源会持续进新 snapshot；
- **方向**：source state（active/disabled/deleted）、显式 API、可选 content-addressed object store；
- **完成**：disable 从下一 snapshot 排除但可恢复；delete 有审计/派生清理；浏览器来源可重建或 UI
  明确选择“不保存原件”；备份恢复测试覆盖。

### R0-3 版本化 schema migration

- **状态**：PLANNED
- **当前问题**：只有 `CREATE IF NOT EXISTS`，无法安全表达 breaking migration；
- **方向**：schema version、向前迁移、备份钩子、核心表无损/派生表重建分类；
- **完成**：至少验证 N-1 → N、失败恢复、空库初始化和重复执行幂等。

### R0-4 错误契约边界修复

- **状态**：PLANNED
- **当前问题**：HTTP controller 直接依赖 adapter `ModelTransportError`；
- **方向**：核心可用性错误或 application 结果语义，adapter 转换，interface 只映射稳定错误；
- **完成**：删除 dependency test 的唯一 exception，HTTP 502 行为不变。

### R0-5 派生版本签名与强制重建

- **状态**：PLANNED
- **当前问题**：source + fingerprint 的幂等查询会在选择新 extractor 前复用旧 revision；snapshot
  ID 包含 vector model ID 但不包含 dimensions、normalizer/index policy version；
- **方向**：定义 extraction/normalization/index projection signature，提供按来源或全库强制重建；
- **完成**：同字节在 extractor/normalizer 版本变化时生成正确新节点；dimensions/index policy
  变化不复用不兼容 snapshot；旧数据有迁移和 rollback 测试。

## 3. P1：准确度优先的摄取和检索

### R1-1 提取质量评测与可选 OCR

- **状态**：PLANNED
- **方向**：建立 DOCX/PDF/Excel layout fixture corpus；逐格式测文本、结构、Locator；OCR 作为
  独立 adapter/Worker 任务，文本 PDF 继续走快路；
- **候选**：表格结构改进、页眉页脚抑制、PDF 多栏阅读顺序、图片 OCR、legacy `.xls` adapter；
- **进入默认条件**：fixture 定位准确率提升，错误率/导入时延/依赖体积在预算内；
- **禁止**：把 OCR 强制放入所有 PDF 热摄取或静默伪造页码。

### R1-2 领域分词与 lexical 查询分析

- **状态**：IN PROGRESS（CJK 子串匹配已落地:trigram tokenizer + 3 字滑窗拆分 + LIKE 兜底）
- **当前问题**：trigram 已覆盖中文 3+ 字子串与 1-2 字短词兜底,但领域缩写、短语边界和同义词仍未针对真实数据优化;
- **方向**：从错误分析产生 phrase、identifier、CJK 和同义词策略;保留原词路线作基线;
- **完成**：编号类不退化,中文/领域类别 Recall/nDCG 有明确提升。

### R1-3 Parent/Child 与上下文检索

- **状态**：PLANNED
- **方向**：小块召回、受控扩大到 parent/相邻节点，回答 evidence 仍带精确 child Locator；
- **进入条件**：长章节问题显示当前 1,600-char chunk 丢必要上下文；
- **完成**：长文准确度提升，evidence token/p95 不越界，无整章无关填充。

### R1-4 Query filter/API 与意图策略

- **状态**：PLANNED
- **工作**：公开 source/media/tag/time filters；为 summarize/enumerate 建立专属、可评测计划；
- **完成**：CLI/HTTP/UI 契约一致，filter 在所有适用 route 生效，权限过滤先于证据输出。

### R1-5 Rerank/Answer 模型矩阵

- **状态**：BLOCKED BY R0-1
- **候选**：chat-fast、reasoner、ali-qwen plus/flash/pro 等按职责独立比较；
- **完成**：固定检索比较 answer，固定 answer 比较 rerank；给出分类质量、p50/p95、token 和失败；
- **原则**：默认优先 fast rerank；只有强模型带来实际准确度增益才承担额外延迟。

## 4. P2：规模与增量效率

### R2-1 Embedding 增量缓存

- **状态**：PLANNED
- **当前问题**：完整 snapshot 会对全部节点重新请求 Embedding，即使 node ID 未变化；
- **方向**：以 node text digest + model ID + dimensions 缓存投影，snapshot 只引用/复制缺失向量；
- **完成**：单文件更新的 embedding 调用与变化节点近似线性，结果与全量重建等价。

### R2-2 ANN VectorIndex adapter

- **状态**：DEFERRED UNTIL THRESHOLD
- **触发**：真实节点规模下 exact semantic search p95 持续 >150 ms，或内存/DB 读取超预算；
- **候选**：Qdrant、Postgres/pgvector、SQLite extension 或本地 HNSW，最终由运维约束决定；
- **完成**：10k/50k/100k/500k benchmark；ANN Recall@k 对 exact 金标准达门；snapshot/model/dimension
  隔离、删除、备份和 fallback 完整；
- **禁止**：因品牌偏好引入外部服务，或只报 QPS 不报 recall。

### R2-3 增量索引物化与 snapshot GC

- **状态**：PLANNED AFTER R0-3
- **方向**：复用未变来源的派生记录，同时维持 immutable snapshot 语义；显式保留/退休/清理策略；
- **完成**：新旧查询不混读，失败不影响 active，磁盘增长可控，可恢复最近 N 个 snapshot。

### R2-4 结构索引规模化

- **状态**：DEFERRED UNTIL PROFILE
- **当前实现**：扫描 snapshot 全部 structural rows；
- **触发**：structural p95 超过 50 ms 且 profiling 指向扫描；
- **方向**：FTS/倒排结构字段或专用索引，保持 title/path/kind 权重语义和 filter。

## 5. P3：记忆和冷层图谱闭环

### R3-1 记忆反馈与访问闭环

- **状态**：PLANNED
- **工作**：公开 access/feedback/promotion/forget API；定义何时自动记录访问，避免每次召回无限强化；
- **完成**：用户可检查/编辑/删除；错误污染率和 retention 行为有评测；删除事件清理所有派生层。

### R3-2 GraphRAG 社区与多跳

- **状态**：DEFERRED
- **触发**：金标显示全局/关系/多跳问题占比高，一跳共享实体扩展不足；
- **候选**：社区发现、层次摘要、bounded multi-hop；
- **完成**：只对适用意图启用；摘要能回到 evidence nodes；增量重算、新鲜度、token/存储/p95
  均有数据；关闭图时核心答案不退化；
- **禁止**：普通 lookup 强制走社区摘要，或让图摘要成为无原文事实。

### R3-3 RAPTOR/HyDE/ColBERT 实验轨

- **状态**：DEFERRED
- **顺序**：先做离线实验 adapter，不改默认 bootstrap；一次一个方法；
- **升级条件**：遵守 decisions 中候选方法证据，目标类别显著改善且总体不退化；
- **回滚**：feature flag 或独立 snapshot，baseline 始终可用。

## 6. P4：可观测性、安全和部署

### R4-1 结构化 telemetry

- **状态**：PLANNED
- **方向**：事件/指标端口，导出 route、model、token、job、ingestion、snapshot 指标和 trace ID；
- **约束**：默认不记录原始文档、完整问题、模型内容或 secret；本地实现仍可无外部依赖。

### R4-2 ACL 与多用户边界

- **状态**：DEFERRED UNTIL REQUIREMENT
- **进入条件**：需要共享部署或多租户；
- **工作**：identity、source/node ACL、filter pushdown、memory ownership、audit、encryption/key rotation；
- **原则**：授权必须在 retrieval 前应用，不能只在返回 UI 隐藏结果。

### R4-3 高可用/服务拆分

- **状态**：REJECTED FOR CURRENT SCALE
- **重新评估条件**：单机写入/容量/故障恢复无法满足已量化 SLO，或组织必须独立部署；
- **前置**：先替换 ports 后端、建立 migration/telemetry，再决定是否拆 API/worker/index service；
- **禁止**：在没有负载数据时把模块边界一比一变成网络服务。

## 7. 明确非目标

- 训练或微调基础模型参数；用户偏置保持显式来源/记忆；
- 通用 Web 搜索默认 fallback；封闭知识库问题不向互联网泄露；
- 无界 autonomous reflection/tool loop；
- 模型生成 provenance、路径或数据库 ID；
- 镜像复制用户文件树作为第二事实源；
- 为“技术先进”同时引入多种向量库、消息队列和微服务。

## 8. 路线图状态迁移

开始实现前，把条目标记为 `IN PROGRESS` 并链接 ADR/评测计划；完成后删除本文件中的实现细节，
将 CURRENT 行为写入唯一 owner 文档，并保留一句完成记录和版本。若实验失败，记录结果到
decisions 并标记 DEFERRED/REJECTED，不能静默消失或反复重做相同实验。
