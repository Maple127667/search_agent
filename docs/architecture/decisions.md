# 架构决策与研究取舍

本文件是设计理由的唯一事实源。其他文档只描述当前行为并链接这里。状态使用：`ACCEPTED`、
`SUPERSEDED`、`DEFERRED`、`REJECTED`。

## 1. 决策目录

### ADR-001 原文件与规范化节点分离

- **状态**：ACCEPTED
- **上下文**：镜像文件树会复制命名/目录噪声，并产生第二份容易漂移的事实；只保留向量又无法
  返回原文位置。
- **决策**：原始内容由外部文件仓库/用户持有；系统保存来源 identity、revision、规范化原文
  节点和 Locator，不构造镜像树。
- **后果**：检索对象统一且可追溯；但浏览器上传若不另存原件，数据库不能独立恢复该来源。

### ADR-002 模块化单体与 Ports/Adapters

- **状态**：ACCEPTED
- **上下文**：当前规模不需要微服务，但 SQLite、向量库、模型与接口都可能更换。
- **决策**：使用 domain → ports → application 核心，adapters 向内实现端口，bootstrap 唯一
  装配，interfaces 只负责传输。
- **后果**：部署简单、测试可替换；边界必须由测试和评审守住，不能靠目录名自觉。

### ADR-003 完整不可变快照与原子发布

- **状态**：ACCEPTED
- **上下文**：增量直接改 active 索引可能造成查询混读、部分构建可见和更新单文件时丢失旧源。
- **决策**：每次语料更新基于所有来源最新 revision 构建完整 snapshot，全部索引成功后才原子
  更新 singleton active pointer。
- **后果**：读取一致、回滚简单；写放大较大，未来需要 snapshot GC 和大规模增量物化。

### ADR-004 混合召回与 RRF

- **状态**：ACCEPTED
- **上下文**：词法擅长精确符号，dense 擅长语义，结构与记忆分数均不在同一量纲。
- **决策**：并发运行按意图选中的路线，以 weighted RRF 融合排名，不直接相加原始分数。
- **后果**：确定、可解释、易消融；权重仍需项目金标调优。

### ADR-005 GraphRAG 作为冷层

- **状态**：ACCEPTED（有限实现）
- **上下文**：关系密集且较稳定的知识适合图扩展，但实体抽取和社区重算不适合频繁写入热路。
- **决策**：snapshot 发布后由 Worker 增量抽实体并构建共享实体边；仅 compare/explain 用一跳
  扩展。社区摘要和任意多跳不进入默认链路。
- **后果**：普通查询延迟不受建图影响；图新鲜度最终一致，当前全局问题能力有限。

### ADR-006 精确余弦作为向量基线

- **状态**：ACCEPTED（规模受限）
- **上下文**：在没有真实规模/召回金标前直接选择 ANN 会增加索引参数和近似误差。
- **决策**：SQLite 持久化 float32，当前 exact cosine 作为金标准；达到实测阈值后仅替换
  `VectorIndexPort`。
- **后果**：正确性确定、部署简单；复杂度 O(N·d)，不适合无界增长。

### ADR-007 证据门优先于流畅回答

- **状态**：ACCEPTED
- **上下文**：自然语言模型可能产生未知引用、无支撑声明或被文档内提示注入。
- **决策**：证据视为不可信数据；回答输出结构化 claims，100% 引用覆盖；Locator 完全由系统
  提供；失败时修复一次后拒答。
- **后果**：牺牲部分回答率换取可验证性；需要评测拒答是否过度。

### ADR-008 文档采用单一事实源 + Diátaxis + 轻量 C4/ADR

- **状态**：ACCEPTED
- **上下文**：旧 `v4-architecture.md` 同时混合现状、论文、路线图、运行和完成定义，造成重复
  与旧默认值残留。
- **决策**：入口、解释、参考、操作、路线图和决策分离；每类信息只有一个 owner；图只画能
  显著降低理解成本的 context/container/component/flow。
- **后果**：新 Agent 有稳定阅读路径；每次行为变化必须同提交更新对应 owner 文档。
- **参考**：[Diátaxis](https://diataxis.fr/)、[C4](https://c4model.com/diagrams)、
  [GOV.UK ADR](https://docs.publishing.service.gov.uk/repos/govuk_publishing_components/adr/0001-record-architecture-decisions.html)。

### ADR-009 现代办公格式使用专用解析器

- **状态**：ACCEPTED
- **上下文**：把二进制文件当纯文本或模型输入会丢结构、位置并扩大攻击面。
- **决策**：`python-docx`、`pypdf`、`openpyxl` 各自封装在单格式 adapter；进入库前执行文件
  大小/页数/单元格/ZIP 膨胀边界；不伪造页码、不执行宏/公式。
- **后果**：结构可检索、故障明确；OCR 和旧 `.xls` 保持独立扩展。

### ADR-010 精确词法与 CJK trigram 分离并版本化迁移

- **状态**：ACCEPTED
- **上下文**：用 trigram 直接替换 unicode61 虽改善中文子串，却使少于 3 字符的 `AI`、`V4`
  等编号无法命中；`CREATE IF NOT EXISTS` 也不会升级现有 FTS tokenizer。
- **选项**：维持 trigram-only；只用 unicode61 + 全表 LIKE；或保留精确表并增加独立 CJK
  trigram 派生表。
- **决策**：`lexical_documents` 固定为 unicode61 精确基线，`lexical_trigrams` 保存同一 snapshot
  的 CJK 子串视图；查询词和短 CJK pattern 严格有界并以稳定 rank 融合。使用
  `PRAGMA user_version` 在事务中重建派生 FTS，核心记录和 active pointer 不迁移。
- **后果**：短编号不退化、中文仍可召回，代价是 FTS 存储约翻倍；版本 0 回滚代码会忽略新增
  表并继续使用精确表。后续核心表迁移仍需独立无损方案。
- **验证**：空库、trigram-only 旧库、重复打开、短编号、长 CJK 上限和稳定排序测试。

## 2. 检索研究取舍

论文只证明其数据集和实验条件下的结果。下表“DEFERRED”不表示方法无效，而表示当前没有
项目内证据证明收益覆盖延迟、成本、更新复杂度和新错误面。

| 方法 | 当前决策 | 项目落点或不采用原因 |
| --- | --- | --- |
| [RAG](https://arxiv.org/abs/2005.11401) | ACCEPTED 核心范式 | 非参数知识与生成分离，支持更新和 provenance |
| [DPR](https://arxiv.org/abs/2004.04906) | ACCEPTED 思想 | dense 补同义改写；不采用 dense-only，精确词保留 FTS |
| [RRF](https://research.google/pubs/reciprocal-rank-fusion-outperforms-condorcet-and-individual-rank-learning-methods/) | ACCEPTED | 异构分数无需校准，延迟低且可解释 |
| [Lost in the Middle](https://arxiv.org/abs/2307.03172) | ACCEPTED 工程启示 | 证据限量、去重、排序，避免整库长上下文 |
| [CRAG](https://arxiv.org/abs/2401.15884) | PARTIAL | 采用检索质量门；封闭库默认不做 Web fallback |
| [Self-RAG](https://arxiv.org/abs/2310.11511) | PARTIAL | 采用显式声明/证据校验；拒绝在线无界多轮反思 |
| [GraphRAG](https://arxiv.org/abs/2404.16130) | PARTIAL/COLD | 采用实体关系扩展；社区摘要需全局问题金标证明 |
| [RAPTOR](https://arxiv.org/abs/2401.18059) | DEFERRED | 递归聚类/摘要增加写入成本、摘要漂移和更新复杂度 |
| [HyDE](https://arxiv.org/abs/2212.10496) | DEFERRED | 每查询增加生成延迟，假设文档可能注入错误细节 |
| [ColBERT](https://arxiv.org/abs/2004.12832) | DEFERRED | token 级向量的存储和运维成本尚无规模收益证明 |

当前没有论文方法被判定为学术上“无效”。项目明确拒绝的是：没有统一评测就叠加方法、把
离线建库放入在线请求、用模型生成的路径替代 Locator、以及为了展示 GraphRAG 而强制所有
查询走图谱。

## 3. 候选方法进入默认链路的证据

任何 DEFERRED 方法必须满足：

1. 使用同一冻结 corpus/snapshot、同一查询集和可重复随机设置；
2. 一次只改变一个变量，保留无该方法的 baseline；
3. 分类别报告 Recall@k、MRR、nDCG、引用 precision/recall/coverage、拒答准确率；
4. 报告 p50/p95、错误率、token、索引时间、存储和更新成本；
5. 主要准确度指标不退化，目标弱项有实际意义提升，且 p95/成本未越过 SLO；
6. 给出失败案例和关闭/回滚方式；
7. 更新本文件 ADR、路线图、模块图、运行配置和测试。

## 4. 新 ADR 模板

新决策直接追加，编号递增：

```markdown
### ADR-NNN 标题

- **状态**：PROPOSED | ACCEPTED | SUPERSEDED | DEFERRED | REJECTED
- **上下文**：具体问题、约束、基线和已有证据。
- **选项**：至少列出维持现状和候选方案。
- **决策**：明确采用什么、适用范围和不包含什么。
- **后果**：收益、代价、失败模式、迁移和回滚。
- **验证**：测试/评测/性能数据链接。
```

已接受决策不能静默改写。若方向变化，新增 ADR 并把旧条目标记 `SUPERSEDED by ADR-NNN`。
