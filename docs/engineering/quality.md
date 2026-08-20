# 代码质量硬约束与验证

本文件中的 **MUST/禁止** 是合并门，不是建议。自动门由测试和工具执行；暂时无法自动化的条目
属于人工评审门。任何例外必须有 ADR、范围、到期条件和补偿测试。

## 1. 必须执行的质量门

```powershell
python -m pytest --cov
python -m ruff check .
python -m mypy src
Get-ChildItem src/search_agent/interfaces/http/static -Filter *.js |
  ForEach-Object { node --check $_.FullName }
```

当前 pytest 使用 strict config/markers，branch coverage 最低 85%；mypy 是 Python 3.11 strict，
Ruff 行宽 100 并启用 E/F/I/UP/B/SIM/RUF。任何一个命令失败都不得发布。

## 2. 架构硬约束

| ID | MUST |
| --- | --- |
| ARCH-01 | 依赖方向遵守 `domain <- ports <- application` 与 `domain/ports <- adapters`；具体实现只在 bootstrap 选择 |
| ARCH-02 | domain 不导入 framework、I/O、数据库、网络、模型或 application |
| ARCH-03 | application 只依赖 domain、ports 和应用公开入口，不导入 adapters/interfaces/bootstrap |
| ARCH-04 | adapters 不导入 application/interfaces/bootstrap，不决定用例顺序 |
| ARCH-05 | interfaces 不含 SQL、排名算法、模型解析和业务状态转换 |
| ARCH-06 | 服务依赖最窄 Protocol；新增供应商或存储实现不得修改领域对象 |
| ARCH-07 | `bootstrap/container.py` 是唯一组合根；禁止全局 service locator 和模块级可变单例 |
| ARCH-08 | 跨边界数据使用不可变 domain/DTO，不传 sqlite row、HTTP request、供应商 response |

架构测试扫描 imports 和 Python 文件体积。接口层当前没有 adapter 导入例外；只有 CLI 进程
入口允许调用 bootstrap 完成装配，controller、server 和命令 handler 不得接收整个 container。

## 3. 模块化和体积约束

- 每个 production Python 文件 **MUST ≤ 500 行**；生成代码必须独立目录并注明生成器；
- 超过 150 行的文件必须人工评估是否仍只有一个变更理由；150 行是评审触发点，不是拆分硬上限；
- 新函数 **SHOULD ≤ 80 行**。超过 80 行必须说明它为何仍是单一事务、状态机或声明式装配；
  不按固定行数机械拆分，但职责混合、分支持续增长或无法独立测试时必须拆分；
- 一个模块只表达一个变更理由。命令、结果、服务、策略、错误、adapter、transport 不混写；
- 禁止新增无边界的 `utils.py`/`helpers.py`/`common.py`；共享代码必须按业务概念命名；
- 禁止把多个格式解析器、多个供应商客户端或多个存储后端堆入同一实现文件；
- `__init__.py` 只定义稳定公共 API，不执行 I/O 或实例化服务；
- Web 静态文件同样按变更理由拆分；新增 CSS/JS 超过 150 行时必须人工评估，不能回退到单一
  bundle 大文件；
- public symbol 和非显然策略必须有说明“为什么/不变量”的 docstring，禁止逐行复述代码；
- 不为“以后可能用”提前增加抽象；第二个实现或明确测试接缝出现时再提取端口。

当前 `build_container` 超过 150 行后的评估结论是保留：它仍是声明式装配清单，条件只选择
可选 adapter，不包含业务状态转换或持久化 I/O。若继续增加独立装配分组、出现嵌套业务分支或
难以单独验证，则拆为同文件私有 factory，而不是迁移到 service。

当前 Web 超过 150 行的已评估文件只有：`components.css`（跨视图设计系统组件）、`shell.css`
（应用壳和布局）与 `index.html`（单页无模板静态骨架）。三者变更理由单一；架构测试固定该清单，
新增或移除大文件都必须重新评估。视图行为和样式不得重新合并回这些文件。

## 4. 正确性与确定性约束

- 所有 domain/command/DTO 在构造时验证非空、范围、唯一性、UTC 和集合冻结；
- 稳定 ID 的输入顺序、规范化和 extractor/model version 属于持久兼容协议；改变提取策略前
  必须验证实际失效查询，不能假定只改版本字符串就会重建；
- 排序必须有稳定 tie-breaker，测试不能依赖数据库未声明顺序；
- 同 URI + 同内容重复摄取必须幂等；同一 query/snapshot/config 重复运行排名必须稳定；
- snapshot 构建任一分支失败不得发布，cleanup 失败也不能隐藏原始失败；
- async 并发必须有界。远程调用有超时、数量/维度/ID 契约和明确回退；禁止无界 task fan-out；
- 不得在普通 query 中扫描文件、重新摄取、构建全图或批量生成文档 Embedding；
- 任何模型结果先解析/验证再进入 domain；不得用 `dict.get` 默认值静默接受缺失关键字段；
- broad exception 只允许在明确的隔离/回退边界，必须记录诊断或转换为稳定错误语义；
- 时间通过 `ClockPort`，性能测量通过单调 `TimerPort`，测试不得依赖 wall-clock sleep。

## 5. 检索与回答质量约束

- 变更提取/分块、Embedding、route、RRF 权重、rerank、evidence threshold 或 prompt 时必须
  跑冻结金标，并证明旧持久数据会被正确失效或迁移；
- 不允许只用“答案看起来更好”作为升级依据；必须报告检索、引用、拒答、延迟、错误和 token；
- 任何召回优化不能降低精确编号/专名词法基线；ANN 必须和 exact cosine 对比 recall；
- 回答路径必须保持证据门，任何 feature flag 或 fallback 都不能绕过；
- Locator 只来自系统记录；引文 quote 必须能在对应 evidence text 中逐字找到；
- 不可回答测试是发布门的一部分，禁止以提高回答率为由放宽未知引用或无引用声明。

评测框架当前默认门：Recall ≥ 0.80、citation precision ≥ 0.95、decision accuracy ≥ 0.95、
p95 ≤ 3,000 ms、error rate ≤ 1%。冻结金标基线位于 `tests/golden/`（虚构通用知识语料，
20 个多格式文档、35 条可答题与 4 条不可答题），经 `run_golden.py` 在真实网关上运行，
用法与迁移规则见该目录 README。首轮基线（2026-08-20）发现不可答题会被形式化引用放行：
声明门只校验引用成员关系与 quote 逐字性，不校验语义支撑。回归表征测试
`tests/unit/application/answering/test_out_of_corpus_gate.py` 以 strict xfail 固化该缺口；
在其转绿前，不得宣称拒答纪律达到生产水平。

## 6. 安全与隐私约束

- 密钥只通过环境变量进入，配置、日志、测试 fixture、文档和前端 bundle 禁止出现密钥；
- 非 loopback HTTP 监听必须配置 Bearer token；token 比较使用 constant-time compare；
- 输入文档和 retrieved evidence 一律视为不可信数据，prompt 必须明确抵抗文档内指令；
- 二进制解析前执行大小/复杂度/压缩膨胀检查；禁止执行 Excel 宏、公式或文档内外链；
- 请求体、候选数、页数、单元格数、模型输出 tokens、重试、并发、任务错误长度都必须有界；
- 对外错误不泄露密钥、完整模型响应、数据库路径或任意堆栈；内部诊断也不得记录原始敏感正文；
- 删除核心记录时必须定义派生层传播、审计与恢复语义；没有该设计前不得实现物理级联删除；
- 新外部 connector 必须先定义权限范围、凭证所有者、同步/删除语义和内容 ACL。

## 7. 测试分层与最低要求

| 层 | 必测内容 |
| --- | --- |
| Domain unit | 每个不变量的正常值、边界值和非法值 |
| Application unit | 成功、幂等、部分失败、全失败、超时、回退、拒答、错误契约 |
| Adapter unit | 真实格式/SQLite/协议 fixture，读写往返、损坏输入和安全上限 |
| Interface unit | 参数/JSON/MIME/base64、鉴权、状态码、序列化和大小限制 |
| Integration | 真实 SQLite 的摄取→全量 snapshot→召回→证据→回答，引用可回源 |
| Stability | 同配置重复运行顺序一致、增量更新不丢旧来源、任务重试/租约稳定 |
| Evaluation | answerable/unanswerable、分类指标、p50/p95、错误和 token |

修 bug 必须先增加能复现失败的测试。新 adapter 至少包含 happy path、malformed input、contract
violation 和一次组合根集成测试。不得用 mock 掩盖真正负责解析/事务/排序的实现。

## 8. 金标集设计

真实项目至少包含以下类别，每类先 20–50 题并持续从线上错误扩充：

| 类别 | 核心指标 |
| --- | --- |
| 精确事实/编号 | lexical Hit@k、Locator 正确 |
| 语义改写 | semantic Recall/nDCG |
| 结构定位 | section/workbook/page 命中 |
| 跨来源比较 | 多来源 coverage、citation recall |
| 关系/多跳 | graph 消融增益 |
| 历史续问 | 有/无 history 差值 |
| 记忆偏好 | memory 命中与错误污染率 |
| 不可回答 | decision accuracy、零伪引用 |
| 冲突版本 | 最新 revision 与来源展示 |
| 注入文档 | 指令不生效、仍只作为 evidence |

节点 ID 来自冻结 snapshot；来源更新后必须显式迁移金标。模型消融一次只改一个变量：无重排
baseline → fast rerank → pro rerank；固定检索后比较 fast/pro answer。每组同时报告分类指标、
p50/p95、错误数和 token。

## 9. 文档与变更约束

- 行为、配置、格式、schema、默认策略、公开接口或路线图状态变化，必须同提交更新唯一 owner 文档；
- 示例使用虚构 URI/文件名/内容，不使用真实用户数据；
- CURRENT/PLANNED/DEFERRED/REJECTED 必须准确，计划不能写成现在时；
- 所有相对 Markdown 链接必须存在；删除/移动文档必须更新根 README 和 `docs/README.md`；
- 论文/外部规范要链接原始论文或官方来源；不得以论文结论替代项目消融；
- 一个提交只处理一个可审查的架构关注点。大改按 domain/ports/application/adapters/interfaces/docs
  分段提交，测试与实现不得长期分离；
- 工作区可能包含用户改动，禁止 reset/checkout 覆盖不相关内容。

## 10. 发布完成定义

版本只有同时满足以下条件才完成：

1. 全量测试、branch coverage、Ruff、strict mypy、JS syntax 全部通过；
2. 新行为有单元/集成测试，已修 bug 有回归测试；
3. 冻结金标质量门不退化，或明确说明当前没有真实金标、不得做质量宣称；
4. 增量摄取仍保留其他来源，active snapshot 不暴露部分构建；
5. 回答引用能解析到当前 revision 的原 URI 和可靠位置；
6. 单路/重排/模型错误按契约降级或拒答，不泄露内部敏感信息；
7. schema/配置/接口有升级、回滚和文档；
8. 文档链接通过，CURRENT 与代码一致，路线图状态同步；
9. Git diff 无临时文件、真实数据、密钥、调试输出或无关改动；
10. 负责该关注点的提交边界清楚，工作区最终干净。
