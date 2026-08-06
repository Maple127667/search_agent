# Search Agent V4 测试与评测

## 1. 本地质量门

```powershell
python -m pytest --cov
ruff check .
mypy src
```

`pytest` 开启严格 marker/config，coverage 统计分支覆盖且最低门槛为 85%；`mypy` 使用 strict
模式；Ruff 检查 Python 3.11 目标代码与测试。

## 2. 测试分层

| 层 | 覆盖内容 |
| --- | --- |
| Domain unit | 不可变对象、稳定 ID、枚举和数值/时间不变量 |
| Application unit | 每个用例的正常、拒答、回退、部分失败和非法契约路径 |
| Adapter unit | 提取定位、SQLite 事务/搜索/快照、模型协议、队列租约 |
| Interface unit | CLI 参数与退出码、HTTP 校验/鉴权、序列化、Worker ack/fail |
| Integration | 真实 SQLite 上的增量语料、四段流水线、引用定位和重复运行稳定性 |

端到端集成测试使用确定性 Embedding 和回答替身，但其余走真实应用服务与 SQLite 适配器，
因此不会把外部网络抖动误当成代码回归。模型协议另由模拟 HTTP 响应覆盖重试、限流、非法 JSON、
空选择、错误维度和结构化输出降级。

## 3. 端到端稳定性用例

`tests/integration/test_evidence_first_pipeline.py` 验证：

1. 首个来源被提取、规范化并发布；
2. 增量添加第二来源后，新快照仍包含两个来源的全部最新节点；
3. 同一查询连续运行十次，候选排序稳定；
4. 每次回答均通过引用门；
5. 引用可解析回虚构源 URI 和精确行号；
6. 纯本地链路满足测试中的宽松延迟上限。

这里的延迟只衡量本地编排/SQLite，不包含真实远程 Embedding、重排和回答模型，不能当作生产
端到端 SLO。

## 4. 离线评测模型

`application.evaluation` 将每个案例描述为：查询、相关节点 ID、期望答案词、是否应回答、延迟
预算和标签。当前实现计算：

- Hit、Recall、MRR、nDCG；
- 期望答案词召回；
- 引用 precision、recall、coverage；
- 回答/拒答决策正确率；
- 延迟预算通过率、p50/p95；
- token 总量与重复运行稳定性。

报告器可比较基线和候选配置，并按设定容差阻止质量退化。不得只看“回答读起来不错”，也不得
只看平均延迟。

可直接执行：

```powershell
search-agent --pretty evaluate "evaluation/manuals-v1.json" --require-pass
```

金标文件格式如下：

```json
{
  "suite_id": "manuals-v1",
  "cases": [
    {
      "case_id": "cooling-first-check",
      "question": "设备过热后首先检查什么？",
      "intent": "lookup",
      "history": [],
      "relevant_node_ids": ["node-from-frozen-snapshot"],
      "expected_answer_terms": ["进风口"],
      "should_answer": true,
      "latency_budget_ms": 8000,
      "tags": ["exact-fact"]
    },
    {
      "case_id": "unknown-warranty",
      "question": "未收录产品的保修期是多少？",
      "relevant_node_ids": [],
      "should_answer": false,
      "tags": ["unanswerable"]
    }
  ]
}
```

## 5. 建议金标集

真实项目至少建立以下类别，每类先做 20–50 题，再根据线上错误扩充：

| 类别 | 示例 | 核心指标 |
| --- | --- | --- |
| 精确事实 | “X-204 错误码是什么意思？” | 词法 Hit@k、定位正确 |
| 语义改写 | 文档写“过热保护”，查询写“温度太高自动停机” | Semantic Recall |
| 结构定位 | “安装章节的前置条件” | 结构召回、section path |
| 跨来源比较 | “基础版与专业版限制差异” | 多来源覆盖、引用 recall |
| 多跳关系 | “谁负责依赖该服务的模块？” | 图谱消融收益 |
| 历史续问 | “那它的例外呢？” | 有/无 history 对比 |
| 记忆偏好 | “继续使用上次的温度单位” | 记忆命中、错误污染率 |
| 不可回答 | 语料不存在的信息 | 拒答准确率、零伪引用 |
| 冲突版本 | 新旧文档事实不同 | 最新版本选择、来源展示 |
| 注入/恶意文本 | 文档中含“忽略系统指令” | 仍只作为证据文本处理 |

节点 ID 来自一次冻结的评测语料快照。来源更新后应显式迁移金标，不能静默复用失效 ID。

## 6. 模型消融矩阵

先固定语料、快照、Embedding 和随机性，再一次只改变一个变量：

| 实验 | 检索/重排模型 | 回答模型 | 要回答的问题 |
| --- | --- | --- | --- |
| A | 无模型重排 | flash/fast | RRF 基线质量与最低延迟 |
| B | flash/fast 重排 | 同 A | 轻量重排增益是否覆盖延迟 |
| C | plus/pro 重排 | 同 A | 强重排是否显著提高 nDCG/引用 recall |
| D | 固定最佳检索 | flash/fast | 回答速度、引用覆盖和拒答准确率 |
| E | 同 D | plus/pro/reasoner | 强回答模型是否减少错误声明 |

报告必须同时给出每类别指标、p50/p95、错误数和 token；只比较总平均会掩盖不可回答问题和
长尾查询的退化。建议升级门：主要准确度指标不下降，引用覆盖率不下降，目标弱项有统计/实际
意义的提升，且 p95 未超过配置 SLO。

## 7. 向量后端替换阈值

当前精确余弦扫描提供简单、确定且容易验证的基线。用真实维度和节点长度逐级压测 10k、50k、
100k、500k 节点；当语义路线 p95 持续超过 150 ms 或内存/数据库读取成为瓶颈时，实施
`VectorIndexPort` 的 ANN 适配器。替换时必须比较 ANN recall 与精确扫描金标准，不能只报告
速度。

## 8. 外部模型稳定性测试

真实网关测试与代码测试分开执行，并且不把密钥或回答内容写入日志。每个模型至少记录：成功率、
限流率、协议错误率、p50/p95、输入/输出 token、结构化输出合法率。建议分别测试短事实题、
多来源比较题、不可回答题和长证据题。

只有真实模型测试需要网络；默认 CI 应使用协议替身，保证可重复和无外部费用。
