# 系统架构

## 1. 目标与优先级

Search Agent V4 是证据优先的本地知识检索助手。优先级固定为：

1. 检索准确度、引用可追溯性与安全拒答；
2. 已发布数据的一致性、故障可降级和行为可测试；
3. 在线延迟与资源成本；
4. 低耦合、清晰边界和可替换基础设施。

原始内容是事实来源。规范化节点、索引、向量、记忆投影和图谱都是可审计的系统数据，其中
索引与图谱必须被视为派生物。系统不构造镜像文件树，也不让模型生成的摘要替代原文证据。

## 2. 当前系统上下文

```mermaid
flowchart LR
    U["用户或调用方"] --> CLI["CLI 进程"]
    U --> WEB["同源 Web 控制台"]
    WEB --> API["HTTP API 进程"]
    CLI --> CORE["应用用例"]
    API --> CORE
    CORE --> DB[("SQLite / FTS5")]
    CORE --> GW["OpenAI 兼容模型网关"]
    WORKER["Worker 进程"] --> CORE
    WORKER --> DB
    FS["本地原文件"] --> CLI
    BROWSER["浏览器选取的文件字节"] --> WEB
```

当前是单机模块化单体，不是分布式系统：CLI、API 和 Worker 可以是不同进程，但共享同一个
SQLite 文件。SQLite 连接在每个进程内串行化写事务；不支持多节点高可用或网络文件系统。

## 3. 容器与进程

| 容器/进程 | 当前职责 | 不允许承担的职责 |
| --- | --- | --- |
| CLI | 读取本地文件、构造命令、输出 JSON、启动服务/Worker | 直接写 SQLite、复制业务规则 |
| HTTP + Web | 校验 JSON/鉴权/大小限制、调用用例、展示证据 | 执行长期图谱构建、保存模型密钥到浏览器 |
| Application Core | 编排摄取、索引、检索、证据、回答、记忆、评测 | 导入 SQLite/HTTP/供应商品牌 |
| Adapters | 实现提取、SQLite、模型、时钟等端口 | 决定业务流程或绕过领域不变量 |
| Worker | 领取带租约任务，调用维护用例并 ack/fail | 参与普通问答热路径 |
| SQLite | 当前所有持久状态与派生索引 | 保存原始文件字节；提供多机一致写入 |
| 模型网关 | Embedding、重排、回答、实体抽取 | 决定最终引用路径或直接修改持久状态 |

## 4. 分层与依赖方向

```mermaid
flowchart TD
    I["interfaces\nCLI / HTTP / Worker"] --> A["application\nuse cases"]
    B["bootstrap\ncomposition root"] --> I
    B --> A
    B --> DAP["adapters\nSQLite / models / extraction"]
    A --> P["ports\nprotocols + boundary DTOs"]
    A --> D["domain\nimmutable rules"]
    DAP --> P
    DAP --> D
    P --> D
```

硬边界：

- `domain` 只依赖标准库和本包内领域辅助；
- `ports` 只依赖 `domain`；
- `application` 只依赖 `domain`、`ports` 和其他应用用例的公开入口；
- `adapters` 只实现 `domain/ports` 契约，不导入 `application/interfaces/bootstrap`；
- 具体实现只能在 `bootstrap/container.py` 选择；
- `interfaces` 只做传输转换和生命周期，不把 HTTP/CLI 形状泄露给应用层。

CLI `main` 是进程入口，允许调用 bootstrap 后立即把结果投影成窄 `CliDependencies`；完整
`ApplicationContainer` 和 `AppSettings` 不得继续传入 HTTP controller、server 或命令 handler。
HTTP controller 只接收其路由实际需要的用例协议、Worker 用例和 HTTP policy。

模型 transport/protocol 错误由 `ports.errors` 定义稳定语义；adapter 负责产生它们，application
只对协议/格式错误执行回答修复，interface 只将 transport 不可用映射为 502，不导入具体 adapter。

## 5. 写入面

```mermaid
flowchart LR
    S["来源字节 + URI"] --> FP["SHA-256 指纹"]
    FP --> EX["按格式提取结构"]
    EX --> N["规范化 + 有界分块"]
    N --> C["事务提交来源/版本/节点"]
    C --> L["并行构建 FTS/结构索引"]
    C --> V["批量 Embedding + 向量索引"]
    L --> R["READY 快照"]
    V --> R
    R --> P["原子切换 active snapshot"]
    P --> J["可选 graph.refresh 任务"]
```

批量来源并发提取；之后总是读取每个来源的最新版本，构建一个完整快照。任何索引分支失败都
标记快照为 `FAILED` 并清理派生数据，不改变当前 active snapshot。图谱构建是发布后的冷层
任务，不阻塞语料可查询。

## 6. 读取面

```mermaid
flowchart LR
    Q["问题 + 意图 + 有界历史"] --> R["确定性路由"]
    R --> L["词法"]
    R --> S["语义"]
    R --> T["结构"]
    R --> M["按需记忆"]
    L --> F["加权 RRF"]
    S --> F
    T --> F
    M --> F
    F --> G["按需一跳图扩展"]
    G --> RR["可选模型重排"]
    RR --> E["阈值/去重/来源覆盖"]
    E --> A["一次回答生成"]
    A --> C["声明与引用门"]
    C --> O["ANSWERED / NEED_MORE_EVIDENCE / REFUSED"]
```

热召回分支并发并各自有超时。单路失败返回诊断并降级；所有热路失败才终止。图扩展必须使用
热召回种子。模型重排失败回退 RRF；任何回退都不得绕过证据选择和声明引用门。

## 7. 不可破坏的系统不变量

1. 一个查询从开始到结束只读取一个 `snapshot_id`；
2. active 指针只能指向 `READY` 快照；
3. 一个快照每个来源最多一个 revision，增量更新不能丢失未修改来源；
4. 来源身份由 URI 稳定决定，内容身份由 SHA-256 和提取器版本决定；
5. 规范化不事实改写，证据文本来自知识节点原文；
6. `Locator` 由系统构造，模型不得生成或覆盖 URI/页码/行号/章节；
7. 每条需引用的事实声明都必须引用本次证据集内的 evidence ID；
8. 模型输出、提取器输出、Embedding 数量/模型/维度必须做契约校验；
9. 图谱和向量是可删除重建的派生层，不是无来源事实；
10. API key 只在服务端环境变量中，非回环地址监听必须配置 Bearer token；
11. 高成本摄取、图谱刷新、记忆清扫不进入普通查询热路径；
12. 关闭任意可选能力后，核心词法检索、证据门和安全拒答仍可工作。

## 8. 当前边界与非目标

- 支持单机 SQLite；不支持多租户隔离、多节点写入和在线 schema migration 框架；
- 浏览器上传的原始字节不会持久化，不能仅凭数据库重建该来源；必须重新上传原文件；
- PDF 只抽取已有文本层，不执行 OCR；Excel 不支持旧二进制 `.xls`；
- 向量后端是精确余弦全扫描，不适合未经评测直接扩展到几十万以上节点；
- 图谱是共享实体形成的一跳节点关系，不包含社区发现、全局摘要或任意多跳 Agent 循环；
- HTTP API 没有来源删除、快照管理、反馈/提升记忆等全部应用能力的公开端点；
- 没有内容级 ACL、磁盘加密、审计控制台和外部可观测性后端；
- `SnapshotState.RETIRED` 已定义但当前发布器不会自动退休旧快照，也没有垃圾回收流程。

这些限制不是隐含承诺。升级路径和进入条件只在 [路线图](../roadmap.md) 维护。
