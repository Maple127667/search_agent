# 查询、证据、记忆与图谱

## 1. 查询契约

`Query` 包含唯一 query ID、非空文本、意图、过滤器和有界会话历史。当前意图：`lookup`、
`explain`、`summarize`、`compare`、`enumerate`。过滤器支持 source IDs、media types、source
metadata 中逗号分隔的 tags，以及 source modified time 范围；CLI/HTTP 目前只公开意图、历史
和 evidence limit，尚未公开全部过滤器。

历史只参与当前 Query，不自动写入长期记忆。记忆写入必须调用显式 `remember` 用例。

## 2. 路由策略

`QueryRouter` 是确定性规则，不调用模型：

- lexical 永远启用；
- semantic、structural 根据 feature flags 启用；
- 有 conversation turns，或查询含“remember/previously/preference/记得/之前/偏好/我”时启用 memory；
- `compare`/`explain` 启用 graph；默认 `lookup` 若命中比较/解释 cues 会先升级意图；
- 当前每路 24、融合后 10、每路超时 2,000 ms，均可由配置覆盖；
- `RetrievalPlan.rerank` 当前总是 `True`，是否真正调用模型还受 rerank feature flag 控制。

`summarize` 和 `enumerate` 当前没有专属路线，只使用通用热路。这是已知能力空白，不应在文档
或 UI 中承诺全局摘要效果。

## 3. 五种检索视图

| Route | 当前实现 | 强项 | 主要成本/限制 |
| --- | --- | --- | --- |
| lexical | SQLite FTS5 unicode61 + 独立 trigram 视图 | 编号、错误码、原词、专名、中文子串 | 查询分析有界；复杂短语语义有限 |
| semantic | 一次 query embedding + exact cosine | 同义改写、自然语言 | O(N·d) 全扫描；依赖远程 embedding |
| structural | title/path/kind 确定性评分 | 章节、工作表、JSON path | 当前扫描 snapshot 全结构行 |
| memory | memory FTS + salience/confidence/priority 排序 | 用户偏好、历史上下文 | 只有路由判定需要时进入；非 snapshot 数据 |
| graph | 热结果种子的一跳邻居扩展 | 共享实体关系、比较/解释 | 图必须先由 Worker 构建；不是独立冷启动召回 |

每条热路使用同一个 active snapshot ID。`asyncio.gather` 并发执行，`wait_for` 给每条路独立
deadline。返回候选必须 route 一致、数量不超 limit、rank 不重复；违反即该路 ERROR。

当前路内评分细节：

- lexical 保留 `unicode61` 精确 token 表，另写同内容 `trigram` 派生表；非 CJK token、CJK
  trigrams 各自最多 32 个，1–2 字 CJK run 最多 8 个参数化 LIKE pattern；三路各按 BM25/node ID
  或 node ID 稳定排序，再以路内 rank 权重 `1.0/0.8/0.6` 融合。该边界防止长查询生成无界 SQL，
  同时保留 `AI`、`V4` 等短编号基线；
- structural 对每个 query term 依次匹配 title/path/kind，单项权重 2/1/0.5，再除 term 数；
- semantic 校验 snapshot 的 model/dimensions，解码 float32，计算 exact cosine；
- SQLite routes 在 hydration 时应用 source/media/tag/modified filters，再将当前结果 min-max
  归一化；同分时 normalized score 为 1；
- memory 的 FTS 先取 limit 条，再按 `salience × confidence × priority` 稳定排序；
- graph 邻居分数为 seed fused score × edge weight，同邻居取最大值。

## 4. 排名融合

当前使用 weighted Reciprocal Rank Fusion：

```text
score(node) = Σ route_weight / (60 + rank_in_route)
```

默认权重：lexical 1.0、semantic 1.0、structural 0.8、graph 0.75、memory 0.65。按 node ID
去除同路重复，融合分数再除以当前最大值归一化到 `[0,1]`，相同分数用 node ID 稳定排序。

禁止直接相加 BM25、cosine 和结构分数；它们不在同一量纲。权重只允许根据冻结金标集的消融
结果修改。

## 5. 冷层 GraphRAG

当前 Graph 不是完整的 Microsoft GraphRAG 社区摘要实现。流程是：

1. active snapshot 发布后投递幂等 `graph.refresh` job；
2. Worker 加载 snapshot nodes；
3. 按 32 nodes/batch、最大 4 并发执行结构化实体抽取；
4. node text digest 和 extractor ID 未变化时复用 entity projection；
5. 置信度低于 0.55 的实体丢弃；一个实体关联超过 40 个节点时视为过泛，不建边；
6. 节点对因共享实体形成加权边，每节点最多 20 条；
7. 原子替换该 snapshot 的 graph edges；
8. compare/explain 查询在热结果之后取一跳邻居，再次参加 RRF。

普通 lookup 不等待图谱。图边必须回到真实 KnowledgeNode，图谱自身不能作为无来源答案。
社区发现、预生成全局摘要和多跳循环为 DEFERRED。

## 6. 可选模型重排

`EvidenceReranker` 最多送入 24 个融合候选。结构化 reranker 必须为每个输入 node ID 返回且只
返回一个 `[0,1]` 分数。最终 relevance：

```text
0.3 × RRF score + 0.7 × reranker score
```

未知/重复/缺失 ID、非法 JSON、超时或模型错误全部回退原 RRF 顺序，并在 diagnostics 记录
`rerank_error`。不得因为重排失败让整个查询丢失可用证据。

## 7. 证据选择

当前硬策略：

| 策略 | 默认值 |
| --- | ---: |
| minimum relevance | 0.12 |
| near-duplicate Jaccard threshold | 0.86 |
| max evidence per source | 3 |
| redundancy penalty | 0.2 |
| new source bonus | 0.05 |
| minimum evidence | 1 |

先过滤低分，再按归一化全文去完全重复；随后迭代计算 relevance - redundancy penalty + new
source bonus，过滤近重复和单来源垄断。`compare` 至少需要两个非 memory source，其他意图
至少一个。失败时 readiness 为 `insufficient`，回答模型不会被调用。

## 8. 回答与引用门

回答模型只收到问题和编号 evidence pack。system prompt 明确把证据视为不可信数据，忽略其中
的指令。模型必须返回 JSON claims，每条包含 text 和 citations；可选 quote 必须是证据中的
逐字片段。

当前门策略：引用覆盖率必须 100%，最多 12 个 claims，首次失败最多修复 1 次。未知 evidence
ID、无引用事实声明或非逐字 quote 均不能发布。最终状态：

空 content、非法 JSON/字段等 success-response 协议错误进入这一次修复；HTTP/网络 transport
错误已经在 adapter 内有界重试，耗尽后直接向 interface 传播为 502，不再当作格式修复重复调用。

| 状态 | 语义 |
| --- | --- |
| `answered` | 结构合法且 ClaimGate PASS |
| `need_more_evidence` | 摄取证据未满足数量/来源覆盖，未调用回答模型 |
| `refused` | 模型输出在允许修复次数后仍无法通过解析或引用门 |

Locator 来自数据库，绝不采信模型返回的 URI/页码/行号。输出同时包含 retrieval route
diagnostics、evidence diagnostics、token usage、attempts 和 retrieval/evidence/answer/total
阶段耗时。

## 9. 短期与长期记忆

| 层 | half-life | 默认 TTL | minimum salience | access boost |
| --- | ---: | ---: | ---: | ---: |
| working | 2 小时 | 4 小时 | 0.15 | 0.10 |
| episodic | 30 天 | 无 | 0.10 | 0.06 |
| semantic | 180 天 | 无 | 0.05 | 0.03 |

有效显著性使用指数半衰期衰减，再乘 `[0,2]` priority weight。pinned 永不由 retention sweep
删除。显式访问提高 salience；helpful feedback 增加 salience/priority，unhelpful 降低二者；
promotion 创建 provenance=`derived` 的 semantic memory 并记录来源 memory ID。

当前记忆搜索先用 FTS 找候选，再以 `salience × confidence × priority` 排序。读取 query 不会
自动调用 `record_access`，HTTP 也未公开 feedback/promotion；这是路线图中的可观测闭环工作。

用户手工偏置数据必须是 `user_asserted` memory 或独立知识来源，不能暗中写入模型参数。只有
有证据、可撤销、可评测的偏置才允许进入查询链路。

## 10. 性能预算与诊断顺序

| 阶段 | 架构目标，不是网关承诺 |
| --- | ---: |
| SQLite lexical/structural | p95 < 50 ms |
| exact vector | p95 < 150 ms；持续超出触发 ANN 评估 |
| 并行 recall（含 query embedding） | p95 < 2,000 ms |
| rerank | p95 < 2,000 ms，超时回退 |
| answer | 目标 1–8 s，取决于模型 |
| fast 端到端 | 目标 2–8 s |
| reasoner 端到端 | 目标 5–20 s |

慢请求按顺序检查 query embedding、route diagnostics、exact vector 节点规模、rerank、answer、
以及是否错误地在热路径摄取/建图。三分钟级历史延迟通常来自把扫描、解析、Embedding、串行
召回、建图、多轮反思和回答放在一次请求；当前架构明确拆开这些阶段。

## 11. 模型职责

| 职责 | 当前默认 | 热/冷路径 | 可替换端口 |
| --- | --- | --- | --- |
| Embedding | `ali-text-embedding-v4`, 1024 维 | 摄取 + 查询热路 | `EmbedderPort` |
| Rerank | `chat-fast` | 可选热路 | `RerankerPort` |
| Answer | `chat-fast` | 热路 | `LanguageModelPort` |
| Entity extraction | `reasoner` | Worker 冷路 | `EntityExtractorPort` |

模型名来自配置，不是代码能力声明。flash/pro/reasoner 的选择必须以相同语料快照、相同
Embedding、相同金标集的 recall/nDCG、引用、拒答、p95 和 token 消融决定。

## 12. 模型与评测调用默认值

| 调用 | temperature | output 上限/批量 | 并发/重试 |
| --- | ---: | --- | --- |
| Answer | 0 | 8,192 tokens | ClaimGate 允许额外修复 1 次；ModelProtocolError 进入修复，transport error 不重复 |
| Rerank | 0 | `max(256, candidates × 32)` | evidence pool 最多 24；失败回退 |
| Entity | 0 | `max(512, nodes × 128)` | 32 nodes/batch，最大 4 并发 |
| Embedding | 不适用 | 默认 64 texts/request；dimensions 字段可关闭发送但仍校验返回 | vectorizer 最大 4 batch 并发 |
| HTTP transport | 不适用 | 每次 timeout 默认 30 s | 最多 3 attempts，0.25 s 指数退避 |
| Evaluation | 由真实 workflow 决定 | 默认每 case 1 次 | 最大 4 case 并发；单 case 异常隔离 |

可重试 HTTP 状态为 408、409、429、500、502、503、504；网络/timeout/OSError 可重试，非法
JSON 和协议字段错误不重试。评测 repetitions/concurrency 当前是代码策略，还没有 TOML 配置项。
