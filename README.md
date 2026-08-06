# Search Agent V4

Search Agent V4 是一个“证据优先”的本地知识检索助手。它不复制原文件树，而是把原文件
保留为唯一事实源，并生成可重建的规范化知识对象、索引快照、记忆和冷层图谱。

当前实现是一套可运行的模块化单体，优先级依次为：

1. 检索准确度、回答可追溯性和安全拒答；
2. 并行热路径与可预测延迟；
3. 低耦合边界，以及存储、模型和索引实现的可替换性。

## 数据与查询链路

```mermaid
flowchart LR
    A["原始文件<br/>唯一事实源"] --> B["发现文件<br/>计算内容指纹"]
    B --> C["按格式提取<br/>保留标题与位置"]
    C --> D["规范化知识对象<br/>稳定 ID + 原文定位器"]
    D --> E["结构感知分块"]
    E --> F["SQLite FTS5<br/>词法与结构索引"]
    E --> G["向量索引<br/>当前为精确余弦基线"]
    F --> H["并行混合召回<br/>RRF 融合"]
    G --> H
    I["短期/长期记忆"] --> H
    J["冷层知识图谱"] -. "复杂关系查询时扩展" .-> H
    H --> K["重排、去重<br/>来源覆盖门控"]
    K --> L["证据约束回答<br/>逐声明校验引用"]
    L --> M["答案 + 原文件路径<br/>精确页/行/章节"]
```

索引、图谱和规范化数据都是派生物，损坏或策略升级时可由原文件重建。增量导入会创建并
原子发布一个新快照，同时保留所有来源的最新版本，不会因只更新一个文件而丢失其他文件。

## 快速开始

需要 Python 3.11 或更高版本。

```powershell
python -m pip install -e ".[dev]"
Copy-Item search-agent.example.toml search-agent.toml
$env:SEARCH_AGENT_API_KEY = "your-api-key"
```

在 `search-agent.toml` 中填写兼容 OpenAI Chat Completions 与 Embeddings 协议的模型网关，
然后执行：

```powershell
search-agent ingest "examples/产品手册.md" "examples/故障指南.txt"
search-agent worker --once
search-agent ask "设备过热后应该先检查什么？" --pretty
```

启动本地 HTTP 服务：

```powershell
search-agent serve
```

然后打开 [http://127.0.0.1:8787/](http://127.0.0.1:8787/)。内置 Web 控制台可直接导入
DOCX、文本型 PDF、XLSX/XLSM、Markdown、纯文本和 JSON 文件，执行带引用问答、写入分层
记忆并触发一个后台维护任务，不需要 Node.js 或单独的前端构建步骤。扫描型 PDF 需要先 OCR；
旧二进制 `.xls` 当前不在支持范围内。

默认监听 `127.0.0.1:8787`。非本机绑定必须设置 `SEARCH_AGENT_HTTP_TOKEN`；此时可在
页面左下角填写 token，它只保存在当前浏览器的 `sessionStorage` 中。模型 API Key 始终只
存在于服务端。

## 文档

- [详细架构与论文取舍](docs/architecture/v4-architecture.md)
- [配置、CLI、HTTP API 与运行维护](docs/operations.md)
- [测试、评测与性能基线](docs/testing.md)
- [模块结构图（SVG）](docs/architecture/search-agent-v4-project-structure.svg)
- [可编辑结构图（Excalidraw）](docs/architecture/search-agent-v4-project-structure.excalidraw)

## 模块边界

```text
domain        纯业务对象与不变量，不依赖框架
ports         存储、模型、时钟、事件、队列的协议
application   用例编排；只依赖 domain 与 ports
adapters      SQLite、提取器、模型客户端等端口实现
interfaces    CLI、HTTP、后台 Worker
bootstrap     唯一允许选择具体实现的组合根
```

依赖方向固定为 `interfaces/bootstrap -> application -> domain/ports <- adapters`。应用层不
导入 SQLite 或模型供应商 SDK，切换到 Qdrant、PostgreSQL、其他模型或对象存储时无需改写
领域规则。

## 开发质量门

```powershell
python -m pytest --cov
ruff check .
mypy src
```

测试覆盖领域不变量、每个应用模块、每个适配器、CLI/API/Worker，以及真实 SQLite 上的
增量导入—混合召回—证据选择—引用回答端到端稳定性链路。覆盖率门槛为 85%。
