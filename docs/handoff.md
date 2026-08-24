# 项目交接与本地记录迁移

> 最近核对：2026-08-24。本文是可替换的续接快照，不是第二份架构说明。代码、测试与
> `docs/README.md` 指向的唯一事实源优先；接手者必须重新执行本文的检查命令，不能假定本机
> 运行状态仍然相同。

## 1. 当前检出状态

核对时仓库位于 `main`，提交为 `95ed844`，与 `origin/main` 对齐且工作区干净。该提交之后若
本文本身产生未提交改动，以 `git status --short` 和 `git log -1 --oneline` 的实时结果为准。

当前主线已经包含：

- V4 模块化单体、窄端口和明确的接口依赖边界；
- DOCX、PDF、现代 Excel、Markdown、JSON 与纯文本提取；
- publication-aware corpus overview：已提取但未发布的来源不会在控制台中消失；
- 按视图拆分的 Web 静态模块，以及对话优先的控制台；
- 虚构通用知识冻结基线和对“形式正确但语义不支撑”的引用缺口表征测试。

本地 `data/` 被 `.gitignore` 排除。核对时其中有已提取目录记录，但没有 active snapshot，已有
快照均为失败状态；本地 HTTP 服务未运行。不要提交、复制到文档或输出其中的来源名称和正文。
重新启动前先阅读 [运行手册](operations.md)，尤其是模型占位地址、备份和失败快照排错部分。

## 2. 本地聊天结论迁移审计

已只读核对本仓库相关的近期 Codex 任务与旧 Git 分支。聊天不是事实源；下表只说明结论最终由
哪份可审查文档拥有，不复制原始对话。

| 讨论主题 | 唯一落点 | 迁移结果 |
| --- | --- | --- |
| 准确度优先、速度其次、证据可回源 | [系统架构](architecture/system.md) | 已固化为目标和系统不变量 |
| 规范化知识对象指回原文件，不构造镜像树 | [ADR-001](architecture/decisions.md) 与 [数据管线](architecture/data-pipeline.md) | 已固化；旧镜像实现被淘汰 |
| 词法/语义/结构/记忆并行，RRF 融合 | [查询管线](architecture/query-pipeline.md) 与 [ADR-004](architecture/decisions.md) | 已实现并有测试 |
| GraphRAG 只作条件冷层 | [ADR-005](architecture/decisions.md) 与 [查询管线](architecture/query-pipeline.md) | 已实现有限一跳；社区/多跳仍暂缓 |
| 短期、长期记忆与显式偏置 | [查询管线](architecture/query-pipeline.md) 与 [路线图 R3-1](roadmap.md) | 基础记忆已实现，反馈闭环待做 |
| 用历史成功路径缩短未来检索 | [路线图 R3-4](roadmap.md) | 本次补档；只能优化路线，不能替代当前证据 |
| 测试集/消融用于筛选方法，不用于宣判论文无效 | [代码质量](engineering/quality.md) 与 [研究取舍](architecture/decisions.md) | 已固化为升级门 |
| 低耦合、清晰边界、多文件、150 行触发评审 | [模块地图](architecture/modules.md) 与 [代码质量](engineering/quality.md) | 已由架构测试约束 |
| chat-first 控制台与可见文件库 | [运行手册](operations.md) | 当前主线已实现 |

## 3. 旧实现与旧数字的处理

本地旧分支 `codex/rewrite-retrieval-core`（`c2ec0cf`）保存过 V2/V3 的镜像目录和长工具循环
实现；`codex/v4-clean-slate`（`1dcacd7`）是现有手册的重建起点。旧分支用于考古，不是恢复
生产功能的来源。

以下内容经过核对后**不迁入 CURRENT 文档**：

- 原始聊天全文、推理记录、用户文件名、语料正文、密钥和机器专属路径；
- V2/V3 的镜像文件树、无界工具循环、在线扫描/建图和第二事实源设计；
- 旧文章中的测试数量、语料规模、模型排名和延迟数字；它们没有当前 V4 的同协议产物，不能
  与现有冻结基线混合，也不能用于质量宣称；
- 教育产品、商业模式和销售路线讨论；它们属于产品立项文档，不属于本技术仓库的架构事实。

“早期检索约三分钟”只保留为问题背景，不是受控 benchmark。任何速度对比必须重新使用同一
corpus、snapshot、问题集、模型和网络条件，并按 [代码质量](engineering/quality.md) 同时报
准确率、引用、拒答、p50/p95、错误和 token。

## 4. 下一位 Agent 的安全续接顺序

1. 按 [文档入口](README.md) 的强制顺序读完前九项规范，再读本文；
2. 运行 `git status --short`、`git branch -vv` 和 `git log -1 --oneline`，确认检出状态；
3. 检查未跟踪的 `search-agent.toml` 或环境覆盖是否指向真实网关，但不得打印密钥；
4. 在修改本地数据库前先备份原始文件与 SQLite；浏览器上传原件不在 SQLite 中；
5. 若无 active snapshot，先区分提取失败与 Embedding/索引失败，不要重复上传或删除目录记录；
6. 修复当前已知的语义支撑/拒答缺口，然后运行冻结金标；
7. 完成任何改动后执行 [质量门](engineering/quality.md)，更新对应唯一事实源，不在本文重复架构。

本文的职责到“让下一位 Agent 知道从哪里继续”为止。完成某项工作后，应更新其正式 owner，
并从本文删除已经过期的临时状态。
