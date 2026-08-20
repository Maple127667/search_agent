# 冻结金标集（通用知识）

本目录是 `docs/engineering/quality.md` §5/§8 要求的冻结金标基线，回答 P0 数据债务。
所有内容为虚构的通用生活知识（健康、烹饪、理财、学习、家居等），不含真实用户数据。

## 内容

- `corpus/`：20 个冻结的多格式文档（Markdown、DOCX、XLSX、TXT、JSON 各 4–5 个）；
- `cases.json`：35 条可答题（按内容哨兵绑定答案所在节点）+ 4 条不可答题（测拒答纪律）；
- `run_golden.py`：在真实模型网关上摄取、按哨兵解析节点 ID、运行评测并输出宏指标。

## 运行

```powershell
python tests/golden/run_golden.py --config search-agent.toml [--require-pass]
```

模型密钥只通过环境变量进入（存在 `.env` 时自动加载）；数据库默认写入
`data/golden/search-agent.sqlite`，解析后的套件与报告输出到 `data/golden/`。

## 迁移规则

- 节点 ID 含有来源 URI，因此 `cases.json` 不冻结节点 ID，而是冻结**语料字节 + 问题 +
  内容哨兵**；运行期用哨兵在知识节点中定位答案节点（唯一最短匹配），与冻结快照等价且
  与检出路径无关；
- 修改 `corpus/` 中任何来源后，必须按 quality.md §8 显式审查并迁移 `cases.json`；
- 2026-08-20 首轮基线发现：4 条不可答题中 3 条被形式化引用放行（声明门只校验引用
  成员关系，不校验语义支撑）。回归表征测试见
  `tests/unit/application/answering/test_out_of_corpus_gate.py`。
