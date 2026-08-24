# Search Agent V4 文档入口

本目录是项目架构、工程约束、运行方式和演进计划的唯一规范入口。文档基线对应
`pyproject.toml` 中的 `4.0.0.dev0`。根目录 `README.md` 只负责项目简介与最快启动，不重复
架构细节。

## 1. 状态词

全文只使用以下状态，避免把目标架构误读成现有能力：

| 状态 | 含义 |
| --- | --- |
| **CURRENT** | 已在 `src/` 中实现，并有测试或运行验证 |
| **PLANNED** | 已确定方向，但尚未实现；必须满足路线图中的进入条件 |
| **DEFERRED** | 有潜在收益，当前证据不足，不应直接进入默认链路 |
| **REJECTED** | 与当前约束不相容；重新采用前必须新增架构决策并提供评测证据 |

没有状态标记的架构说明默认描述 **CURRENT**。路线图中的内容默认是 **PLANNED** 或
**DEFERRED**，绝不能在对外接口中宣称已经可用。

## 2. 新 Agent 必读顺序

一个不了解项目的新 Agent 应按以下顺序阅读，随后才修改代码：

1. [系统架构](architecture/system.md)：目标、边界、进程、数据流与不可破坏的不变量；
2. [模块地图](architecture/modules.md)：目录、模块职责、端口和组合根装配；
3. [数据与摄取](architecture/data-pipeline.md)：格式抽取、稳定 ID、规范化、SQLite 与快照；
4. [查询、记忆与图谱](architecture/query-pipeline.md)：召回、融合、证据门、回答与冷层任务；
5. [代码质量硬约束](engineering/quality.md)：必须通过的自动门和人工评审门；
6. [变更手册](engineering/change-playbook.md)：添加格式、后端、模型、接口或用例的固定步骤；
7. [运行手册](operations.md)：安装、配置、CLI、HTTP、Worker、备份与排错；
8. [路线图](roadmap.md)：已知债务、演进顺序、进入条件和明确非目标；
9. [架构决策](architecture/decisions.md)：研究方法、已采用/暂缓原因和变更决策模板。
10. [交接与本地记录迁移](handoff.md)：当前检出状态、旧分支去向和聊天结论迁移审计；只作
    续接入口，不覆盖前九项规范。

如果只需要运行项目，阅读根 `README.md` 和 `operations.md` 即可。如果需要重构或新增能力，
上面的十项全部属于必读材料；前九项是规范，最后的交接页只能补充当前状态。

## 3. 单一事实源

每类信息只由一个文档拥有，其他文档只能链接或给一句摘要：

| 信息 | 唯一事实源 |
| --- | --- |
| 项目定位、快速启动 | 根 `README.md` |
| 当前系统边界与不变量 | `architecture/system.md` |
| 包、模块、端口、装配关系 | `architecture/modules.md` |
| 格式、分块、ID、表结构、快照 | `architecture/data-pipeline.md` |
| 检索参数、回答门、记忆、GraphRAG | `architecture/query-pipeline.md` |
| 论文和架构取舍 | `architecture/decisions.md` |
| 测试、覆盖率、代码约束、完成定义 | `engineering/quality.md` |
| 具体扩展步骤 | `engineering/change-playbook.md` |
| 命令、配置、API、部署与故障处理 | `operations.md` |
| 未来能力与触发阈值 | `roadmap.md` |
| 当前检出状态、旧分支和聊天迁移审计 | `handoff.md` |

代码中的 `pyproject.toml`、`search-agent.example.toml` 和 SQLite `_SCHEMA` 是相应机器可执行
事实。文档必须在改变这些事实的同一提交中更新；发现冲突时，先以代码和测试确认当前行为，
然后立即修正文档，不能长期保留两套说法。

## 4. 文档结构为什么这样设计

信息架构采用 Diátaxis 的“解释、操作指南、参考”分工，并用 C4 的系统/容器/组件层次限制图的
粒度；架构决策使用轻量 ADR 记录上下文、决策与后果。这里没有单独维护一份重复的“大而全
设计书”，因为它最容易与代码漂移。参考：[Diátaxis](https://diataxis.fr/)、
[C4 Model](https://c4model.com/diagrams)、
[GOV.UK ADR 实例](https://docs.publishing.service.gov.uk/repos/govuk_publishing_components/adr/0001-record-architecture-decisions.html)。

## 5. 从文档重建的验收标准

只依据本目录，一个新 Agent 应能正确恢复以下内容：

- Python 3.11+ 的 `src` 布局、依赖方向和唯一组合根；
- 五层代码边界，以及每个应用用例的命令、结果、服务、策略和错误语义；
- 六类提取器、稳定 ID、结构感知分块和原文定位器；
- SQLite 的目录、快照、四类检索派生视图、记忆、图谱、事件和任务数据；
- 完整写入链路与查询链路，包括并发、超时、回退和拒答行为；
- CLI、HTTP、Web 控制台和 Worker 的公开边界；
- 当前限制、禁止事项、未来演进阈值和发布质量门。

“重建”指架构和行为等价，不要求逐字还原当前实现。任何重建都必须通过
`engineering/quality.md` 中的自动化门与端到端契约。

## 6. 文档变更规则

- 架构、接口、配置、数据模型、默认策略或支持格式变化时，文档必须同提交更新；
- 新决策只追加到 `architecture/decisions.md`，不在多处复制理由；
- 新计划只写入 `roadmap.md`，实现后移动到对应 CURRENT 文档并删除路线图副本；
- Mermaid 是流程和依赖图的首选；现有 Excalidraw/PNG/SVG 只作为视觉资产，不承载唯一事实；
- 示例必须使用虚构名称和 URI，不能暴露真实文件名、密钥或用户数据；
- 每次交付运行本地链接检查与完整质量门，禁止留下失效链接和旧默认值。
- `handoff.md` 只保存可验证的状态与到唯一事实源的链接；更新时替换旧状态，不积累原始聊天、
  用户语料、密钥、机器路径或已被代码否定的结论。
