# Agent Core v2 设计笔记

本文记录新一版 agent 流程的讨论结论。它不是归一化方案文档，而是聊天入口、工具调用、检索问答、存储动作和最终回答的核心架构草案。

## 已确认原则

- 暂时不重构归一化、索引、镜像生成等已有模块。
- 保留现有 Web/API/CLI 的外部兼容性。
- 重构重点是 agent 聊天核心，而不是继续在旧流程上叠补丁。
- 入口保持简洁：用户面向的是一个统一聊天框，而不是多个独立功能入口。
- 普通聊天不能被强行塞进检索流程；如果不需要本地文件或写入动作，模型应直接自然语言回答。
- 进入本地检索或存储流程后，需要有结构化过程记录，便于前端展示工具调用、证据链、耗时和错误。
- 领域偏置、别名、经验规则不写死在代码里，应放在动态根目录对应的知识区或索引数据中。

## 第一层 LLM 调用

第一层 LLM 类似普通 chat model，但额外提供两个高层函数。

### `local_answer_request`

含义：这是一个需要先搜索本地文件树、镜像库、索引、记忆或知识区，再进行回答或返回文件的请求。

覆盖场景：

- 基于本地文件的问答。
- 查找某个文件在哪里。
- 根据用户描述寻找候选文件。
- 发送、导出、返回某个文件。
- 需要引用本地证据的总结、对比、统计、代码解释、文档解释。

第一层只负责判断“需要本地能力”，不负责具体检索。进入该函数后，由后续 local agent 再决定搜索、读取镜像、读取源文件、WebSearch 或继续补证据。

### `store_request`

含义：这是一个需要写入、保存或整理的请求。

覆盖场景：

- 保存长期记忆。
- 保存普通文件或笔记。
- 保存密钥、token、apikey 等私密信息。
- 保存检索别名、领域知识、搜索扩展规则。
- 处理带文字说明的上传附件，并根据文字意图整理到合适位置。

第一层只负责判断“这是写入动作”，不在第一层细分 memory/file/secret/knowledge/attachment。进入该函数后，由 storage agent 再进行细分、权限处理、路径规划和落盘。

## 混合最终回答模式

最终回答采用混合模式。

普通聊天：

- 不调用工具。
- LLM 直接输出自然语言。
- 不要求 `final_answer` tool。

本地检索或存储流程：

- 内部使用结构化 `final_answer` 收口。
- 前端只展示自然语言答案，不展示原始 JSON。
- 结构化结果用于稳定携带 citations、证据链、工具调用、耗时、状态、错误信息。

这样可以同时保留普通聊天的自然体验，以及复杂任务的可追踪性和可验证性。

## 已收敛主题

- `local_answer_request` 之后的本地检索 agent 状态机已经收敛为 planning、parallel collectors、file mirror/source reads、ranking、coverage advisory、final compose tool loop。
- 证据是否足够不再由固定数量或独立 coverage LLM 裁判决定；coverage gate 只提供 advisory state，final compose LLM 负责判断是否继续请求工具。
- 文件级镜像读取优先于相邻 chunk 补读；高相关候选文件会升级到 `read_file_mirrors` 或明确 source read。
- 工具调用在前端以进程中心和折叠证据链展示，原始 JSON 只留在调试详情。
- storage agent 已分为入口分流、路径规划和落盘执行；memory/file/secret/knowledge 走不同安全边界。
- trace/log 已分成用户可读的 compact progress、API result、以及开发排查用的 `chat_traces.jsonl`；疑似 secret 会脱敏。

## 归一化 Tag 现状

当前归一化已经会生成 tag，但 tag 来源并不统一。

非媒体文件主要使用规则和解析器生成 tag，例如文件类型、编码、换行、Markdown 标题、front matter、任务列表、链接、代码 symbols、配置键、表格字段、Excel sheet 名、PDF 元数据、附件、注释、隐藏 sheet 等。

图片、视频、扫描 PDF 在启用 LLM 归一化且 vision client 可用时，会请求视觉模型返回 `tags`、`objects`、`ocr`、`visible_text`、`segments`、`inferences`，并把 LLM tags 合并到 attributes/manifest/chunks 中，同时加入 `llm_normalized`。

如果媒体文件没有启用 LLM 或模型不可用，会生成基础 metadata tags，例如 `image`、`png`、`width:...`、`height:...`、`visual_llm_pending`，文件状态通常是 `pending`。这些 tag 能用于基础召回，但不能代表已经完成语义理解。

因此，现有 tag 可以作为检索线索和候选扩展来源，但不能直接当作高置信语义分类。新 agent 的证据门控应把 tag 当作弱证据：可以帮助召回、扩词、文件聚类，但最终是否采用仍要看文件镜像内容、chunk 内容、来源类型和 LLM/规则给出的相关度评分。

## 本次重构边界

本次重构只重写聊天核心和检索问答流程。

范围内：

- 第一层 LLM 入口判断。
- `local_answer_request` 后的本地检索 agent。
- `store_request` 后的存储分流入口。
- 工具调用协议、工具执行器、证据模型、证据门控、最终回答收口。
- 面向前端的工具过程 trace 适配层。
- 与现有 `/api/chat`、CLI `agent-kb chat`、测试对象的兼容层。

范围外：

- 不重构归一化格式、视频抽帧、图片 OCR/视觉描述、Excel/Office/PDF 解析。
- 不重构 SQLite index schema，除非为了适配新 evidence model 增加兼容字段。
- 不引入向量库作为 v2 必需依赖。
- 不做多用户化。
- 不重写整个 Web UI，只调整聊天工具过程展示所需的数据结构和渲染。
- 不把领域偏置、固定 broad 列表、业务关键词写进代码。

## 与当前实现的关键差别

当前实现已经有入口分流、检索、rank、coverage、read mirror、compose 阶段工具请求等能力，但它们被揉在一个大型流程里，边界不清晰。

v2 的目标不是删除已有能力，而是重排职责：

- 入口层只判断：直接回答、本地能力、存储能力。
- 检索层只负责：找候选、读证据、判断证据是否足够。
- 存储层只负责：判断写入类型、规划路径、落盘、重建索引。
- 回答层只负责：基于已确认的证据回答；如果缺工具可获得的信息，就请求工具，而不是把缺口写进最终答案。
- trace 层只负责：把内部工具过程翻译成人能看懂的时间线，并保留原始调试信息。

## `local_answer_request` 后的目标流程

进入本地检索 agent 后，流程应是：

1. 解析用户问题，识别目标、约束、可能的文件类型、是否需要多文件覆盖、是否是找文件或发送文件。
2. 并行运行多个 collector：文件名/路径、目录树、SQLite FTS、symbols、tags、attributes、manifest、记忆/知识区、明确路径读取、必要时 WebSearch。
3. 每个 collector 返回候选文件和自评信息，包括 `relevance`、`matched_by`、`matched_terms`、`reason`、`suggest_read_full_file`、耗时。
4. evidence gate 过滤低相关候选，合并重复文件，区分弱命中和强命中。
5. 对高相关候选升级为文件级读取，优先读取 normalized mirror；镜像缺失、过期或用户明确要求源文件时，再读取 source file。
6. coverage gate 只产出覆盖度状态和缺口建议，不作为 final answer 前的硬裁判。
7. final answer LLM 同时接收 `local_evidence`、`coverage_state`、`read_only_checks` 和可用工具：先自行判断证据是否覆盖问题核心；证据足够就直接回答；亲自判断证据不足且可通过工具补足时，才返回 tool requests 继续检索。
   - `coverage_state` 不允许触发独立的“证据是否足够”LLM 裁判；它只能作为 final answer LLM 的输入。证据足够时应只产生一次 final compose LLM 调用，避免无意义的额外判断轮。
8. 如果 final answer 阶段发现仍缺某个可读取文件或可搜索关键词，必须返回工具请求继续检索，而不是在答案中说“需要进一步打开文件”。
9. 只有当工具无法补足，或知识库确实没有证据时，才输出证据不足说明。

## 退出目标

满足以下条件，才认为这轮 agent core v2 重构完成。

- 归一化、索引、文件树、配置、记忆、密钥等现有能力没有行为性回退。
- 现有测试全部通过，并补充 v2 agent 流程测试。
- 普通聊天不会进入本地检索链路；例如“你好”应直接自然语言回答。
- 写入类请求能进入 `store_request`，并正确分流到 memory/file/secret/knowledge/attachment，敏感值不得出现在公开 tool trace 中。
- 本地问答必须带 citations；证据不足时必须明确说明不足，而不是猜测。
- 高相关文件不能只停留在 chunk 证据；回答前必须读取 normalized mirror 或可用 source file。
- 如果模型知道还需要打开某个文件，系统必须继续调用读取工具；最终答案里不能出现“需要进一步打开某文件才能确认”这类可执行但未执行的半截结论。
- 多文件问题不能靠固定证据数量结束；必须按覆盖度判断是否已经覆盖候选文件集合。
- 低相关证据不得进入最终 evidence chain 和 citations。
- 前端默认展示自然语言答案和摘要工具时间线，原始 JSON 只能在折叠调试详情里看到。
- timing 必须包含请求总耗时、LLM 耗时、collector 耗时、文件读取耗时、最终回答耗时；前端显示的总耗时应接近用户实际等待时间。
- 不允许通过在代码中写死领域关键词、业务 broad 列表、项目偏置知识来通过测试。
- 完成前必须回头精简既有机械拆分：凡是只为了降低 `chat_agent.py` 行数、只搬运小函数、只制造“架构感”、或没有行为修复/重复消除/测试边界收益的拆分，都必须合并、删除，或在审计文档中给出明确保留理由。

## 已落地的小型重构切片

### Entry intent protocol

已在 `agent_protocol.py` 中表达 v2 的高层入口意图：

- `direct_chat`：普通聊天，直接自然语言回答。
- `local_answer_request`：需要本地文件树、镜像、索引、记忆或知识区参与的请求。
- `store_request`：需要保存、写入或整理的请求。

当前实现仍保留 legacy action 作为外部兼容层，例如 `conversation`、`answer`、`search`、`send_file`、`save_memory`、`save_secret` 等。新入口意图会映射到这些旧 action，因此现有 Web/API/CLI 和测试不需要一次性改动。

收敛说明：`agent_core.entry_intent` 只有 `agent_protocol` 一个生产消费者，且内容属于入口工具协议而不是独立 agent 行为，已合并回 `agent_protocol.py`，避免为了 `core` 命名保留薄层。

第一层 LLM prompt 已开始收敛到两个高层函数：

- `local_answer_request`
- `store_request`

同时仍接受旧 schema，避免已有模型测试和外部调用立即失效。

`select_entry` 的 trace 结果中会额外带上 `intent` 字段，供前端后续按 v2 概念展示工具过程。旧字段 `entry`、`action`、`args` 保持不变。

### Entry router extraction

已新增 `agent_core.entry_router`，把第一层 LLM 路由从 `chat_agent.py` 中抽出：

- `entry_router_system_prompt()` 统一维护第一层高层函数 prompt。
- `route_entry_with_llm()` 负责调用 LLM、解析高层 schema、兼容 legacy schema，并返回当前外部接口仍使用的 legacy action。
- `planning_context()` 负责裁剪上文，只把必要的 last user、last answer、最近消息和上一轮 citations 提供给入口路由。
- `agent_protocol.parse_json_object()` 提供共享 JSON 解析工具，入口路由、回答规划、存储规划和最终工具请求解析共用同一协议层实现。

这一切仍然保持 `/api/chat`、CLI、现有 `tool_calls` 和 legacy action 兼容。它只是把入口判断从巨型聊天文件中分离出来，为后续 `local_answer_request` 状态机和 `store_request` storage agent 继续抽离做准备。

### Entry heuristic extraction

已新增 `agent_core.entry_heuristics`，把入口层的无 LLM fallback 和路由纠偏规则从 `chat_agent.py` 中抽出：

- `heuristic_plan()` 负责密钥、记忆、文件保存、检索扩展知识、普通聊天、发送文件、纯搜索和默认本地问答的 fallback 路由。
- `coerce_plan()` 负责校正 LLM 或外部路由返回的 legacy action：未知 action 回落到 heuristic，普通聊天不会被误转成 answer/search，非纯搜索问题不会被错误当作 search-only。
- `is_conversation_request()`、`is_pure_search_request()`、`strip_command_words()` 和 `is_greeting()` 统一维护入口启发式判断。
- `conversation_system_prompt()` 和 `fallback_conversation_response()` 统一维护普通聊天的系统提示与无 LLM 降级文案。

边界：该模块不读取索引、不做本地证据 probe、不调用 LLM；密钥识别、secret 提取、记忆标题、检索扩展解析由 chat 层通过 `EntryHeuristicHooks` 注入，避免入口 core 直接绑定存储实现。

退出目标：后续入口层应继续只由 `entry_router`、`entry_heuristics` 和 `local_evidence_route_probe` 三段组成，`chat_agent.py` 不再复制普通聊天/纯搜索/发送文件/保存类入口规则。

### Local evidence route probe extraction

已新增 `agent_core.local_evidence_probe`，把入口层的“本地证据强命中纠偏”从 `chat_agent.py` 中抽出：

- `local_evidence_route_probe()` 在索引存在时执行一次轻量 retrieve probe，用 focus terms、symbol terms、命中来源类型、原始分数和匹配词数量计算 confidence。
- 当 LLM 或 heuristic 可能把问题路由成普通聊天时，如果 probe 发现强本地证据，会把入口纠偏为本地文件问答。
- probe 的输出保持旧 trace 形状：`should_answer`、`reason`、`best_confidence`、`top`。

边界：该模块不生成动态 focus terms、不直接绑定 `retrieve()` 实现、不访问 LLM；focus terms、fallback terms、retrieve、term matching、fuzzy relevance 和去重函数都由 chat 层注入。这样 probe 策略可测试，同时不把检索实现或项目偏置写进入口 core。

退出目标：入口层三段式已经成形：`entry_router` 负责 LLM 分流，`entry_heuristics` 负责无 LLM/强规则 fallback，`local_evidence_probe` 负责本地证据纠偏。后续应继续把它们作为独立入口 adapter，而不是把规则重新堆回主聊天流程。

### Conversation context extraction

已新增 `agent_core.conversation_context`，把历史上文裁剪和追问上下文化从 `chat_agent.py` 中抽出：

- `history_context()` 从外部传入的消息列表中提取最多 8 条上下文、上一轮用户问题、上一轮回答摘要和最近引用证据。
- `contextualize_question()` 生成供 LLM 分析/回答使用的中文上下文提示，明确“当前最后一条用户指令优先”。
- `contextualized_retrieval_question()` 生成供检索使用的紧凑英文上下文，避免把完整历史污染检索词。
- `context_has_citations()` 和 `looks_like_question_or_file_request()` 支持“上一轮有引用、当前像追问”时从普通 conversation 转入 local answer。

这块对应 Web/外部适配器的接口边界：核心聊天仍然可以保持无状态调用；Web 或 QQ 适配器可以先查询本地持久化上文，再把裁剪后的 `history` 传入，而不是要求每次把完整会话塞进 prompt。

### Progress trace extraction

已新增 `agent_core.progress_trace`，把前端实时进程展示所需的工具调用压缩和回调列表从 `chat_agent.py` 中抽出：

- `ToolProgressList` 在工具调用 append/extend/insert 时向 `progress_callback` 发出事件。
- `compact_progress_tool_call()` 和 `compact_progress_value()` 负责裁剪长文本、长数组和大对象，避免进程中心被完整证据正文撑爆。
- callback 异常会被吞掉，不能影响主问答流程。

这层只负责 trace 适配，不参与检索、证据门控或回答决策。后续 Web、CLI、日志系统可以复用同一套 compact trace，而不是各自裁剪一遍。

### Query planning primitive extraction

已新增 `agent_core.query_planning`，把本地检索 planning 中可复用的 query 规范化策略从 `chat_agent.py` 中抽出：

- `sanitize_retrieval_query()` / `sanitize_retrieval_queries()` 负责清洗过长 query、路径 query、低信号 term 和重复项。
- `retrieval_query_terms()`、`is_low_signal_cjk_query_term()`、`term_in_text()` 和 `cjk_overlap_ratio()` 负责 query term 提取与中英文弱匹配。
- `path_query_label()` / `path_query_terms()` 负责把 `src/foo/bar_config.py` 这类路径转成更适合 FTS 的短 query。
- `expand_queries()` 负责把初始 queries、动态 focus terms、知识区 query expansion、project map symbols/path 合并成最终检索计划。
- `knowledge_expansion_terms()`、`load_query_expansion_rules()` 和 `coerce_query_expansion_rules()` 负责读取动态根目录下的 `_agent_workspace/knowledge/query_expansions.json`，让偏置/别名仍在知识区而不是代码里。

`chat_agent.py` 仍负责构建 project map、调用 LLM 做 bootstrap；但 query hygiene、知识区 query expansion 和扩展组合已经可以被 collector、benchmark 或外部适配器独立复用。

### Project map extraction

已新增 `agent_core.project_map`，把 planning 阶段的 SQLite 项目地图读取从 `chat_agent.py` 中抽出：

- `build_project_map()` 负责读取文件数、chunk 数、evidence type 分布、file type 分布、相关路径和相关 symbols。
- `project_map_paths()` 负责按 terms 匹配 source/normalized/summary，并在无 terms 时按 runtime/test/config/doc 优先级返回代表性路径。
- `project_map_symbols()` 负责按 symbol term 匹配 symbols；无匹配时返回 fallback symbol 列表，并通过 `matched` 标记区分。

这层只读 `index.sqlite`，不生成 query、不调用 LLM，也不决定是否检索。`chat_agent.py` 仍负责把 question/analysis 转成 terms，并把 project map 作为 planning/expand_queries/final fallback 的上下文。

### Collector runtime extraction

已新增 `agent_core.collector_runtime`，把本地证据收集里的并发运行时从 `chat_agent.py` 中抽出：

- `parallel_retrieve_queries()` 负责并行执行多 query retrieve、保持结果顺序、处理超时和异常。
- `run_parallel_read_collectors()` 负责并行运行 source grep 与明确文件读取两个 read collector。
- `collector_batch_result()` 和 `elapsed_ms()` 负责统一 collector 批处理耗时统计。

### Line range aggregation extraction

已新增 `agent_core.line_range`，把“读取某文件第 N-M 行”的 deterministic aggregation 从 `chat_agent.py` 中抽出：

- `parse_line_range_request()` / `asks_line_range()` 负责识别英文、中文和 `path:start-end` 形式的行号请求。
- `aggregate_line_range()` 优先读取 live source line range；没有 source 或 source 不可用时，回落到 `index.sqlite` 的 chunks 表。
- `source_line_range_hit()` 生成 `source://...` 的 live source 证据 hit，并保留 `source_newer_than_index` 等 tag。
- `resolve_source_path()`、`span_start_line()`、`span_end_line()`、`strict_span_start_line()` 和 `source_line_chunk_id()` 负责索引路径解析、span 行号解析和稳定 chunk id。`span_start_line()` 保持 line-range 聚合所需的宽松解析；ranking/fallback 使用 `strict_span_start_line()`，避免把非正文 metadata span 当成强行号证据。

这层不决定用户问题是否应该走 line range，也不参与最终回答；`chat_agent.py` 只在 deterministic aggregation 阶段调用它，并继续保持旧 `aggregate_evidence` tool trace。

### Inventory aggregation extraction

已新增 `agent_core.inventory_aggregation`，把文件清单、符号清单和通用 inventory scan 从 `chat_agent.py` 中抽出：

- `aggregate_file_inventory()` 负责从 `files/chunks` 表生成文件清单证据，并保留 python/test/config/doc/directory 等过滤模式。
- `aggregate_symbol_inventory()` 负责按 source pattern 和 symbol kind 从 `symbols/chunks` 表生成符号清单。
- `inventory_scan()` 和 `inventory_all_chunks()` 为 count/list 聚合提供只读候选扫描。
- `row_to_search_hit()` 统一把 SQLite chunk row 转成 `SearchHit`，避免不同聚合器各自维护转换逻辑。
- `file_inventory_filter()`、`file_inventory_directory()`、`symbol_inventory_source_patterns()` 和 `symbol_inventory_kind_filter()` 保留旧过滤语义，暂不改变匹配宽窄。

这层不决定用户是否在请求清单，也不改变最终回答 fallback；`chat_agent.py` 仍负责入口判断、analysis 和 trace 组装。后续可以继续把 count/week aggregation 接到同一类 deterministic aggregation 模块下。

### Count aggregation extraction

已新增 `agent_core.count_aggregation`，把数量统计和周报周数统计从 `chat_agent.py` 中抽出：

- `aggregate_count()` 负责把已有证据、inventory scan 结果合并成去重 source 计数。
- `looks_like_week_count_question()` 识别 week/周相关统计任务。
- `aggregate_week_count()` 和 `week_markers()` 负责从文件名、summary、正文中抽取日期、年周、中文第 N 周、英文 Week N 等 marker，并按 marker 去重。
- 周报计数在初始候选为空时会回落到 `inventory_all_chunks()`，避免“已经归一化但粗检索没召回”时直接答找不到。

这层不生成 subject、terms 或聊天策略；`chat_agent.py` 仍负责 `_guess_subject()`、`_keyword_terms()` 和 relevance scorer 注入。这样 count/week 逻辑可以独立测试，同时不把业务偏置或 broad 列表写进 core 聚合器。

### Candidate file extraction

已新增 `agent_core.candidate_files`，把候选文件合并与候选置信度补全从 `chat_agent.py` 中抽出：

- `merge_query_file_candidates()` 合并每个 query 的 file gate 结果，并保留最高置信度候选。
- `merge_candidate_files()` 合并初始工具候选、query gate 候选和 compose 阶段请求候选。
- `build_candidate_file_hits()` 把 existing hits + inventory hits 转成去重、排序后的 `candidate_file` 证据和候选文件 records。
- `candidate_source_paths()` 提供 coverage/rank 阶段使用的去重 source 列表。
- `high_value_candidate_sources()` 标记更适合升级为文件级镜像读取的文档、数据、配置和媒体候选。
- `CandidateConfidenceInputs` 和 `with_candidate_confidence()` 统一把 focus 命中、fallback terms、path mention、候选 score、runtime code/doc 类型偏好合成 0-100 的文件级置信度。

这层不访问 SQLite、不读取文件、不生成领域关键词；`chat_agent.py` 只负责注入动态 focus terms、fallback terms、`term_in_text`、`fuzzy_relevance` 和 `path_mentioned` 这些当前工作区相关谓词。数据库查询型的工具请求解析已单独放到 `agent_core.requested_files`。

### Candidate inspection extraction

已新增 `agent_core.candidate_inspection`，把候选文件的 manifest/attributes 结构化读取从 `chat_agent.py` 中抽出：

- `inspect_candidate_files()` 并行 inspect 候选文件，保持候选顺序，并在单个候选失败时跳过该候选而不拖垮整批。
- `inspect_candidate_file()` 读取外层注入的 `inspect_path` 结果，生成结构化 inspection 记录和 `inspect_candidate_files` 证据 hit。
- `relevant_file_chunks()`、`symbol_preview()`、`render_inspection_evidence()` 负责从 attributes 中提取相关 chunk、symbols、config/import/media segment 等结构化摘要。

这层不自己生成搜索词、不访问 SQLite、不决定是否需要 inspect。`chat_agent.py` 仍负责根据 question/analysis 生成 terms、判断是否是结构/标签/证据块问题，并注入 relevance scorer 与 path mentioned 判断。这样 inspect 执行器可以复用在后续多轮工具调用中，而不继续扩大主聊天流程。

### Requested file resolver extraction

已新增 `agent_core.requested_files`，把 compose 阶段 LLM 请求读取文件镜像时的 SQLite 路径解析从 `chat_agent.py` 中抽出：

- `candidate_files_for_requested_paths()` 根据工具请求里的路径，从 `files` 表解析 source/normalized/evidence metadata，并返回 candidate file records。
- `lookup_requested_file_rows()` 负责 exact match、normalized `.md` suffix match、suffix path match 和 basename fallback。

这层只做只读索引查询，不读取镜像正文，也不决定证据是否足够。路径清洗函数和 index 文件名由外层注入，避免把聊天协议或具体常量写死在 core 模块里。

### Answer output extraction

已新增 `agent_core.answer_output`，把最终 `/api/chat` / `ChatResult.result` 的公开结果结构从 `chat_agent.py` 中抽出：

- `citations_from_hits()` 负责按 `source_path + span` 去重并生成 citation dict。
- `build_answer_result()` 负责组装 `question`、`contextualized_question`、`answer`、`citations`、`web_citations`、`hits`、`file_evidence`、`read_only_checks`、`tool_calls`、`query_plan`、`collector_batches` 和 `timing`。
- `split_answer_for_display()`、`evidence_chain_steps()`、`citation_evidence_items()` 和 `evidence_chain_summary()` 在同一模块内维护前端使用的 `evidence_chain` 展示结构。

边界：这层不排序证据、不决定 coverage、不调用 LLM、不执行工具；它只把已经完成的回答状态转成稳定 API 结果。

精简说明：原 `agent_core.answer_display` 只有 `answer_output` 一个生产消费者，属于过薄 adapter，已合并回 `answer_output`。后续 Web/API 输出字段变更应优先修改 `answer_output`，不要再把结果结构拼装散回 `chat_agent.py`，也不要重新拆出没有独立生命周期的展示薄层。

### Tool request parser consolidation

compose 阶段模型输出中的工具请求解析已归并到 `agent_protocol.py`：

- `tool_request_from_text()` 判断一段模型输出是否是严格 JSON 工具请求。
- 支持普通 JSON 和 fenced JSON。
- 直接复用 `parse_json_object()` 和 `parse_agent_tool_requests()`，避免协议解析逻辑分散在 `agent_core` 小模块中。
- 无效 JSON、自然语言回答或没有有效工具请求时返回空对象。

这层只负责“识别是否要继续工具调用”，不执行工具、不决定最大轮次，也不改变最终回答 prompt。它是 final compose LLM 驱动多轮工具调用的稳定入口。

### Read-only validation extraction

已新增 `agent_core.read_only_validation`，把回答前的只读验证命令执行和 fallback 文件扫描从 `chat_agent.py` 中抽出：

- `run_read_only_validation()` 执行固定白名单的只读 inventory/search。
- 有 `rg` 时使用 `rg --files` 和固定 glob 的 `rg -n`；没有 `rg` 时使用 Python fallback。
- `validation_roots()` 负责 source/normalized 根目录去重。
- `validation_terms()` 负责过滤短词、重复词和敏感词。
- `python_file_inventory()`、`python_text_search()`、`run_read_only_command()` 统一返回前端 trace 所需的命令形状。
- `is_private_runtime_file()` 跳过 `index.sqlite`、`.sqlite`、`.pyc` 和 `__pycache__`。

这层不判断“是否应该验证”，不生成检索词，也不写文件。`chat_agent.py` 仍负责根据问题类型、证据类型和 project map 决定是否触发验证，然后把纯参数传给 core。

### Source grep collector extraction

已新增 `agent_core.source_grep`，把 live source grep collector 的执行层从 `chat_agent.py` 中抽出：

- `source_grep_evidence()` 在 source root 内只读扫描允许的文本/代码文件，并生成 transient `SearchHit`。
- `source_grep_file_allowed()` 约束可扫描文件类型、隐藏目录、runtime 文件和大小上限。
- `source_grep_path_filters()` / `source_grep_path_matches()` 处理用户显式提到的路径过滤。
- `source_newer_than_index()` 通过 normalized manifest 判断 live source 是否比索引更新。
- `should_run_source_grep_after_retrieve()` 判断初始索引召回后是否需要补跑 live source grep。
- `should_scan_source_grep()` 判断单次 source grep collector 是否应该实际扫描源文件。
- `source_path_evidence_type()` 和 `source_grep_chunk_id()` 统一生成 source grep evidence metadata。

这层不生成搜索词、不猜问题语义；`chat_agent.py` 仍负责把问题转成 `wants_code_snippet`、`wants_reference_location`、`wants_concrete_value`、`coverage_mode`、focus 命中等事实信号，再把 terms/path_filters/should_scan 传入 core。

### Source file reader extraction

已新增 `agent_core.source_file_reader`，把 compose 阶段 `read_source_files` 工具的直接源文件读取执行层从 `chat_agent.py` 中抽出：

- `read_source_files()` 按模型请求的路径读取 live source 文本，生成 `source_file` 级 `SearchHit` 和前端 trace record。
- `resolve_source_file()` 负责 source root 内路径解析、路径逃逸阻断和 basename fallback。
- `read_source_text()` 负责和旧实现一致的 BOM/UTF-16/UTF-8 读取与换行规范化。
- 读取结果保留 `live_source`、`direct_source_read`、`source_newer_than_index`、`focused_excerpt`、`source_truncated` 等 tags。

这层不自己决定是否需要读取源文件，也不生成焦点词或证据窗口；外层继续注入路径清洗函数和 `evidence_text_selector`。这样 final compose LLM 请求 `read_source_files` 时，工具执行可以独立测试，而不是散在主聊天流程中。

### Mentioned file reader extraction

已新增 `agent_core.mentioned_files`，把“用户问题中明确提到文件名或路径时自动读取证据”的执行层从 `chat_agent.py` 中抽出：

- `read_mentioned_files()` 从 `files/chunks` 表匹配完整 source path、normalized path、唯一 basename 和显式路径 token。
- `read_mentioned_source_files()` 在 live source 比 normalized/index 更新时读取当前源文件，优先返回 `mentioned_source_file` 证据。
- `source_text_chunks()` / `source_text_chunk()` 负责把 live source 文本按行切块，生成 `source://...` 的 `SearchHit`。
- normalized 证据仍标记为 `mentioned_file`，stale live source 证据保留 `live_source`、`source_newer_than_index` 等 tags。

这层不决定问题是否需要本地检索，也不参与 rank；`chat_agent.py` 仍负责在 read collector 阶段触发它，并用统一 collector scoring/rank/coverage 继续处理结果。它直接服务于“模型或用户知道要看哪个文件时，不应停在提示用户打开文件”的目标。

### Adjacent chunk reader retired

历史 `agent_core.adjacent_chunks` 曾用于在命中 chunk 后补读同文件相邻 chunk。收敛审计发现它已经不在生产检索链路中被调用，只剩死包装、测试和文档说明；继续保留会误导系统仍依赖 chunk 邻接补读。

当前策略是：初始证据收集后把高相关候选升级为文件级 `read_file_mirrors`，final compose 阶段也优先读取明确目标文件镜像。相邻 chunk reader 已删除；如果将来重新引入，必须证明它解决了文件镜像无法覆盖的真实行为问题。

### File mirror reader extraction

已新增 `agent_core.file_mirror_reader`，把文件级 normalized mirror 读取执行层从 `chat_agent.py` 中抽出：

- `read_file_mirrors()` 并行读取已筛选候选文件，并保持候选顺序。
- `read_file_mirror()` 负责路径逃逸检查、跳过 `source://`、读取 mirror 文本、生成 `file_mirror` 级 `SearchHit`。
- 读取结果保留 `status`、`confidence`、`threshold`、`strategy`、`truncated`、`selected_segments` 等 trace 信息。
- LLM 明确请求的 mirror 会保留更高 score，方便 final compose 阶段优先使用。

这层不计算候选置信度，不决定 threshold，也不生成 focus terms。`chat_agent.py` 仍负责把问题、analysis、候选文件转成已排序的候选列表，并注入 `evidence_text_selector` 来决定大文件是全读还是 focused excerpt。

### Answer planning adapter extraction

已新增 `agent_core.answer_planning`，把本地问答 planning 的 LLM prompt、analysis schema 归一化和 bootstrap 解析从 `chat_agent.py` 中抽出：

- `AnalysisSignals` 是旧启发式层提供给 core 的纯信号，包括是否 count/list/specific lookup/comparison，以及猜测 subject/unit。
- `analyze_question()` 负责调用 analysis LLM；失败时走 `fallback_analysis()`。
- `normalize_analysis_payload()` 统一校正 `intent`、`coverage_mode`、`needs_inventory`、`evidence_goal`、`stop_when`。
- `bootstrap_agent()` 和 `bootstrap_result_from_payload()` 负责解析 bootstrap planner 返回的 analysis、queries 和 initial tool requests。
- `plan_queries()`、`plan_queries_system_prompt()` 和 `build_plan_queries_messages()` 负责 query 生成 LLM 调用；失败时回到 `chat_agent.py` 提供的 fallback queries。
- prompt 文本由 `analyze_question_system_prompt()`、`bootstrap_system_prompt()`、`build_*_messages()` 维护。

`chat_agent.py` 现在只保留 `_analysis_signals()` 包装，把旧的 count/list/symbol/comparison 判断结果传入 core。这样 analysis/bootstrap 的 LLM 接口已经独立，后续可以把更多 planning 状态机移动到 core，而不继续在主流程里堆 prompt。

### Evidence gate extraction

已新增 `agent_core.evidence_gate`，把本地问答流程中的证据门控核心规则从 `chat_agent.py` 中抽出：

- `EvidenceGateSignals` 表达一个证据候选的门控信号，包括焦点词覆盖、collector 自评分、路径强命中、深度 collector、结构化聚合、权威证据类型、会话上下文、具体值要求等。
- `decide_evidence_gate()` 负责根据这些信号给出 `keep`、`confidence`、`threshold`、`reason`。
- `evidence_gate_threshold()` 负责按问题形态给出门槛，例如具体值问题、多文件覆盖问题、对比问题、总结/统计问题。

`chat_agent.py` 现在只负责把 `SearchHit` 转成 gate signals，并继续保持旧 `rank_evidence` / `coverage_check` tool_calls 结构。这样后续可以逐步把 collector 自评分、文件级读取、coverage gate 都接到同一个 evidence model 上，而不是让相关度判断散落在大流程中。

### Coverage gate extraction

已新增 `agent_core.coverage_gate`，把“证据是否够了、是否继续补查”的核心分支从 `chat_agent.py` 中抽出：

- `CoverageSignals` 表达 coverage 决策输入，包括已选 source、可用 source、高价值 source、具体值 source、是否多文件覆盖、是否对比问题、stop_when 是否满足、focus coverage 等。
- `FocusQuality` 表达焦点词覆盖情况。
- `decide_coverage()` 负责输出 `sufficient`、`should_continue`、`reason`、`missing_sources`、`supplement_limit`、`stop_policy` 等旧接口字段。
- `desired_coverage_source_count()` 明确多文件任务的目标覆盖数量：小集合尽量全覆盖，大集合按比例覆盖并设置上限。

`chat_agent.py` 现在负责把当前 `SearchHit` 列表和问题分析转成 coverage signals，再把结果作为原有 `coverage_check` tool_call 输出。这样“是否继续查”开始从大流程里独立出来，后续可以把 collector、文件级读取和 final answer 的继续请求都接到这个 gate 上。

后续架构修正：coverage gate 不再作为最终 LLM 前的独立裁判，也不再单独触发一个 pre-compose LLM 工具循环。它现在是 advisory state：

- 有 LLM 时，不再在 final compose 前运行 coverage supplement。
- `coverage_state` 会直接传给 final compose LLM。
- final compose LLM 自己判断证据是否足够：足够时直接输出答案；不足且可补足时返回 tool requests，再进入工具轮继续收集。
- 无 LLM 的 fallback 路径仍可以运行 deterministic supplement，因为此时没有模型能做“够不够”的主判断。
- 这样证据足够时只需要一次 final LLM；证据不足时也由同一个 final LLM 继续驱动工具，而不是先经过另一个 LLM 判断层。

### File evidence reader extraction

已新增 `agent_core.file_evidence`，把大文件证据窗口选择从 `chat_agent.py` 中抽出：

- `select_file_evidence_text()` 负责在小文件直接全读、大文件按窗口打分抽取之间切换。
- `file_evidence_windows()` 负责按字符预算拆分大文件，并保留行号和字符范围。
- `chat_agent.py` 仍负责生成动态 focus terms、判断是否 summary/count/list 类任务，然后把这些纯信号传给 core。
- 现有 `focused_excerpt`、`full_mirror`、`head_fallback` metadata 保持兼容。

这块的目标是让“读完整镜像/源文件、避免只读文件头、保留晚段命中”成为独立策略，后续可以替换为更强的文件级 reader，而不继续扩大 `chat_agent.py`。

### Storage planning extraction

已新增 `agent_core.storage_plan`，把写入类请求的自动分类和路径规划从 `chat_agent.py` 中抽出：

- `plan_storage()` 负责 LLM 存储规划、fallback 降级、动态目录覆盖和异常兜底。
- `fallback_storage_plan()` 保持无 LLM 时的基础分类能力，例如偏好记忆进入 `preferences`。
- `sanitize_storage_plan()`、`safe_storage_relative_path()`、`safe_storage_category()` 负责约束目录名和相对路径，防止路径逃逸。
- 传给存储规划 LLM 的 args 会剔除 `value`、`api_key`、`password` 等敏感字段。
- `save_secret` 不调用 LLM 规划，直接走 fallback 分类，避免把密钥值或上下文交给规划模型。

`chat_agent.py` 现在只保留 `_plan_storage()` 兼容包装，实际规划逻辑由 core 模块承担。

### Storage executor extraction

已新增 `agent_core.storage_executor`，把写入类请求的落盘执行从 `chat_agent.py` 中抽出：

- `execute_storage_action()` 统一执行 `save_secret`、`save_memory`、`save_file`、`save_knowledge`。
- `StorageExecution` 返回前端 trace 所需的 `primary_tool`、`primary_args`、`message`、`item`、`rebuilt_index`。
- `save_memory`、`save_file`、`save_knowledge` 会在写入后重建索引。
- `save_secret` 不重建检索索引，返回低权限公开项，不把密钥值放进普通检索库。
- `chat_agent.py` 继续负责追加 `tool_calls` 和兼容外部 `ChatResult` 结构。

这让写入类入口逐步形成独立 storage agent：入口判断、存储规划、执行落盘三层已经开始分离。

### Storage intent helper extraction

已新增 `agent_core.storage_intent`，把写入类 heuristic 中的检索扩展/别名规则解析从 `chat_agent.py` 中抽出：

- `extract_query_expansion()` 解析“把 A 当作 B 搜索”、`query expansion: A -> B`、`alias A to B` 等输入。
- `looks_like_query_expansion_instruction()` 会排除疑似密钥内容，避免把 secret 当成检索扩展知识保存。
- `split_query_terms()` 负责清洗、拆分、去重触发词和扩展词。

同时，`chat_agent.py` 的入口 heuristic 已复用 `storage_executor` 中的 `extract_secret()`、`secret_name()`、`secret_scope()`、`memory_title()`，不再维护第二套写入辅助规则。

### Direct retrieval entry extraction

已新增 `agent_core.direct_retrieval`，把 legacy `search` / `send_file` 入口的直接检索执行从 `chat_agent.py` 中抽出：

- `execute_direct_retrieval()` 统一执行直接搜索和发送文件候选检索。
- `file_candidates()` 负责从命中证据中去重并排序候选文件，优先普通文件，避免记忆文件抢在源文件前面。
- `chat_agent.py` 仍负责追加 `retrieve` 和 `agent_entry_tool_executed` trace，保持现有 Web/API 响应结构。

这块不是本地问答 agent 的主链路，但它让入口层的 legacy 兼容行为继续从聊天主流程中剥离。

### Compose evidence context extraction

已新增 `agent_core.compose_context`，把最终回答前的证据窗口选择策略从 `chat_agent.py` 中抽出：

- `ComposeEvidenceOptions` 表达 compose 阶段需要的纯信号：是否跨文件、是否对比、是否具体值、intent。
- `compose_evidence_limit()` 决定最多把多少条 ranked evidence 放进最终回答窗口。
- `prioritize_file_mirrors_for_compose()` 优先把文件级 mirror/source 证据排在 chunk 前，并按 source 去重。
- `compose_text_budget()` 和 `compose_hit_text_limit()` 给文件镜像更大的文本预算，避免最终 LLM 只看到标题段或短 chunk。
- `annotate_compose_evidence_item()` 给 payload 标注 `evidence_granularity=file_mirror` 或 `chunk_or_inspect`，并给 mirror 加上“这是文件级证据”的指令。
- `compose_local_evidence_payload()` 负责把 ranked hits 转成最终 LLM 的 `local_evidence` payload，按预算调用外层注入的 evidence preview formatter。

当前已抽出证据窗口选择、文本预算、payload 标注和 `local_evidence` 构造；最终 LLM 调用、compose 阶段工具循环和 fallback answer 仍在 `chat_agent.py` 中，后续继续拆。

### Compose answer message extraction

已新增 `agent_core.compose_answer`，把最终回答 LLM 的 system prompt 和 user payload 构造从 `chat_agent.py` 中抽出：

- `compose_answer_system_content()` 统一维护最终回答阶段的核心约束：证据优先、coverage 只是参考、缺可执行工具时返回 tool requests、不要把“需要打开文件”写成最终答案。
- `compose_answer_payload()` 统一构造 `question`、`analysis`、`evidence_window`、`available_tools`、`tool_response_format`、`coverage_state`、`local_evidence`、`read_only_checks`、`web_evidence`。
- `build_compose_answer_messages()` 返回稳定的两段 message 结构，供 `chat_agent.py` 调用 LLM。

`chat_agent.py` 现在仍负责准备 local evidence / web evidence、调用 client、执行 compose 工具循环和 fallback answer 的高层编排；但 prompt/payload 已经成为可测试、可替换的 answer adapter 层。

本轮补强：`coverage_state.should_continue` 不能独立触发工具调用；compose LLM 必须先比较 `question` 与 `local_evidence`，证据足够就直接回答，只有亲自判断缺口可被工具补足时才返回 `tool_requests`。这条规则已由 `test_compose_llm_owns_coverage_decision_before_supplementing` 和 compose prompt 单测保护。

### Answer preparation extraction

已新增 `agent_core.answer_preparation`，把最终回答前的证据验证和 trace 预览从 `chat_agent.py` 中抽出：

- `verify_evidence()` 生成 `sufficiency`、authoritative/secondary sources、数字冲突和对比冲突信号。
- `read_evidence_limit()` 统一决定 `read_evidence` trace 展示多少条证据：跨文件覆盖和对比问题会扩大窗口，普通问题保持紧凑。
- `evidence_preview()`、`hits_result()`、`web_result_preview()` 统一维护工具调用 trace 的稳定字段，包括截断状态、collector 自评分和正文长度。
- `numeric_values_by_source()` 负责从证据正文中抽取带单位的数字值，用于冲突提示。
- `read_only_validation_terms()` 和 `should_run_read_only_validation()` 负责回答前只读验证的纯策略：从 subject、问题关键词和命中文件名生成验证词，并根据问题形态、证据类型和 project map 判断是否值得跑只读检查。

边界：这层不决定是否继续检索、不调用 LLM、不执行只读命令；`chat_agent.py` 仍负责把当前问题语义转成 comparison/cross-file/read-only signals，并把 policy 输出传给 `agent_core.read_only_validation` 执行器。

退出目标：后续 compose 阶段的上下文准备应继续复用这些 helper，不再在主流程或 Web trace 中复制 evidence preview / verification 字段。

### WebSearch tool extraction

已新增 `agent_core.web_search_tools`，把公开 WebSearch 辅助能力从 `chat_agent.py` 中抽出：

- `can_web_search_text()` 负责外部检索前的隐私门控，阻止密钥、个人记忆、私有路径和明显本地/个人内容进入 WebSearch。
- `web_search_for_expansion()` 负责 planning 阶段的公开背景搜索和扩展词提取；关键词提取函数由 chat 层注入，避免在 core 写项目偏置词。
- `run_agent_web_search_tool()` 负责 compose 工具阶段的 WebSearch 执行、错误记录、query 级 blocked/error/ok 摘要和结果预览。
- `dedupe_web_results()` 和 `web_expansion_terms()` 统一维护 Web 结果去重和扩展词生成。

边界：WebSearch 只能补充外部公开背景、术语或最新公开信息；不能替代本地知识库证据，也不能推断本地文件事实。chat 层仍负责决定是否提供 `web_search_client`，以及把 Web 结果作为 `web_evidence` 传给最终回答。

退出目标：后续工具执行适配器继续调用该模块，不再在主流程里复制 WebSearch 隐私门控和结果摘要逻辑。

### Fallback answer helper extraction

已新增 `agent_core.fallback_answer`，把无 LLM 或 LLM 异常时的低风险 fallback helper 从 `chat_agent.py` 中抽出：

- `fallback_code_snippet()`、`asks_code_snippet()`、`code_fence_language()` 和 `trim_code_snippet()` 负责代码片段类回答。
- `fallback_config_answer()`、`config_key_values()` 和 `is_manifest_like_hit()` 负责配置键值回答，并避免把 `.manifest.json` 中的 `source_path` / `normalized_path` 当作真实配置值。
- JSON / TOML / INI / YAML 风格配置会尽量通过结构化 parser 解析，混合镜像文本中的单行键值也会被兜底提取。
- `extract_markdown_table_answer()`、`extract_markdown_table_aggregate_answer()`、`markdown_tables()` 等负责 Markdown 表格中的列值、sum/average/max/min/count 等无 LLM fallback。
- `fallback_direct_answer()` 负责从 ranked hits 中优先选择用户显式提到路径的表格/直接值证据。
- `fallback_comparison_answer()` 负责对比类问题在无 LLM 时的多 source 证据摘要。
- `select_fallback_snippet()` 负责按外层注入的 provider 顺序选择第一条可用通用 fallback snippet，避免 `chat_agent.py` 维护长 `or` 链。
- `compose_direct_table_fallback()`、`compose_generic_fallback_answer()`、`compose_count_fallback()`、`compose_line_range_fallback()`、`compose_file_inventory_fallback()`、`compose_symbol_inventory_fallback()` 负责直接表格答案、通用证据摘要、count/list/line-range 聚合结果的无 LLM 文案格式化。
- `fallback_reference_location()`、`fallback_symbol_location()`、`fallback_hit_location()` 以及 `asks_*_location()` / `reference_lines()` 负责引用位置、定义位置和普通文件位置类 fallback，避免主流程维护第二套正则。

`chat_agent.py` 仍保留 `_fallback_config_answer()`、`_extract_markdown_table_answer()`、`_fallback_reference_location()` 这类兼容包装，因为它们依赖当前问题的关键词提取或旧调用名；纯解析、格式化和位置判断逻辑已经进入 core。

退出目标：fallback 的高层装配已抽到 `agent_core.fallback_answer.compose_fallback_answer()`；`chat_agent.py` 只保留兼容包装和 hooks 注入。后续不再为降低主文件行数继续机械拆 fallback，除非出现重复逻辑或真实行为问题。

### Final answer guard retired from runtime

历史 `agent_core.compose_guard` 曾用于把候选最终答案再交给一个 guard LLM 判断是否需要工具。该运行路径和历史 adapter 已删除：

- 不再出现 `compose_answer -> guard -> compose_answer` 的额外 LLM 跳转。
- final compose LLM 同时承担“证据够不够”和“是否请求工具”的判断。
- 如果 final compose 返回 tool requests，工具循环执行后再回到同一个 final compose。
- 如果 final compose 返回自然语言，就直接作为最终答案。

边界：`coverage_state` 仍会作为 advisory trace 展示给前端，但它不再触发独立 LLM 判断；旧日志中的 `compose_answer_guard` 展示标签可以被 Web 兼容读取，但新运行链路不再产生该步骤。

### Tool loop budget policy

已新增 `agent_core.tool_loop_policy`，把工具循环的预算上限从 `chat_agent.py` 中抽出：

- `supplement_round_limit()` 只给无 LLM fallback 的 coverage supplement loop 设置最大轮次。
- `agent_tool_round_limit()` 只给 entry/compose 阶段的 LLM tool request loop 设置最大轮次。

边界：这层不判断证据是否足够，不触发工具，也不生成 `tool_requests`。证据是否够由 final compose LLM 基于 `local_evidence` 和 `coverage_state` 判断；预算策略只是防止重复工具请求或异常链路无限循环。

### Tool execution state merge

已增强 `agent_runtime`，把工具执行结果回写到 `AgentToolState` 的状态合并从 `chat_agent.py` 中抽出：

- `merge_hits_by_chunk()` 统一按 `chunk_id` 合并证据，默认保留更高 score 的 hit，并支持聚合类证据在同分时显式替换。
- `AgentToolStateMergeHooks` 把候选文件合并、候选 source 列表、高价值 source 判断和 source 去重作为外层注入策略。
- `apply_tool_execution_to_state()` 接收 `AgentToolExecutionResult`，更新 merged hits、candidate files、candidate source paths、high value candidate sources 和 file mirror evidence。
- `tool_execution_has_new_evidence()` 统一判断本轮工具执行是否产生可继续 rank/compose 的证据：本地 hits 或 web results 可以继续；只有文件候选 metadata 不足以继续。
- `collector_batches_from_execution_summary()` 和 `evidence_collection_from_tool_execution()` 负责把首轮 LLM 工具执行结果转换成 `EvidenceCollectionResult`，包括 context hits 合并、候选文件合并和 collector 耗时统计。
- LLM 工具执行链路现在端到端传递 `AgentToolExecutionResult`，不再把 hits/files/web_results/summary 拆成松散 tuple 后再重新封装。

边界：runtime 只维护多轮工具调用后的状态一致性，不做 rank、coverage 或 final answer 判断；`chat_agent.py` 仍负责在状态更新后调用 rank/coverage，并继续把 coverage 作为 compose LLM 的 advisory 输入。

### Focus terms extraction

已新增 `agent_core.focus_terms`，把动态检索焦点词从 `chat_agent.py` 中抽出：

- `fallback_focus_terms()` 从当前问题中提取通用焦点词，包括中文短语、检索 token 和精确 token。
- `dynamic_focus_candidates()` 合并 question、analysis.subject 和 project_map 中已经命中的 symbol/tag 信号；path 只作为相关性过滤上下文，不直接把路径名变成焦点词，避免 `control` / `readme` 这类路径词污染问题焦点。
- `dynamic_focus_terms()` 使用 `index.sqlite` 的 files/tags/symbols 元数据给候选词打分，偏向具体、稀疏、能落到真实 source 的词。
- `metadata_focus_stats()` 统计候选词在 files/tags/symbols 中覆盖了多少 source。
- `focus_terms()` 和 `term_in_hit()` 给 ranking、evidence gate、collector 自评分复用。

边界：

- 该模块不新增项目领域的 broad/bias 词表。
- 项目相关扩展仍应放在动态根目录知识区，例如 `_agent_workspace/knowledge/query_expansions.json`，而不是写死在 Python 代码中。
- tags/symbols 只来自归一化镜像和索引，是知识库数据本身，不是全局偏置；路径名不作为动态焦点词来源。

退出目标：

- 后续 evidence gate、collector score、source grep 继续只调用 `focus_terms()` / `term_in_hit()`，不再在主流程里复制焦点词算法。
- 如果要支持更强的标签拆词，应优先增强归一化 tags 和 project_map/index schema，而不是添加硬编码 broad 列表。

### Evidence ranking extraction

已新增 `agent_core.evidence_ranking`，把证据排序、gate 后过滤、多源选择和 ranking report 从 `chat_agent.py` 中抽出：

- `rank_evidence()` 负责把 raw hits 转成 ranked hits，并输出原有 `rank_evidence` tool_call 使用的 report。
- `EvidenceRankingOptions` 表达本轮问题的纯信号：是否跨文件、是否对比、是否要代码、是否要引用位置、是否要具体值、是否要结构化 inspect。
- `EvidenceRankingPredicates` 是 chat 层注入的少数判定回调：焦点覆盖、模糊相关度、具体值、引用行和 evidence gate 决策。
- `gate_ranked_evidence()` 统一把 gate 结果写入 `gate:<confidence>` tag，并记录被过滤证据。
- `adaptive_evidence_limit()`、`diverse_source_hits()`、`diverse_comparison_hits()`、`cap_low_value_duplicates()` 统一维护证据预算和 source 多样性。

边界：

- ranking core 不直接调用 LLM、不读取文件、不做检索。
- ranking core 不生成 focus terms，也不保存项目偏置；focus 和相关性由上游模块传入。
- chat 层仍负责把问题语义转成 options/predicates，因为这些判断依赖当前 agent 的工具链和 fallback 策略。

退出目标：

- 后续 collector 自评分、文件级读取、coverage state 都应复用同一个 ranked evidence 结构。
- ranking 报告应继续作为 Web 前端“证据链/工具调用”的稳定调试入口。

### Collector scoring extraction

已新增 `agent_core.collector_scoring`，把证据搜集者自评分和 query 命中文件的置信度门控从 `chat_agent.py` 中抽出：

- `CollectorScoringSignals` 表达本轮问题和 query 的纯信号：focus terms、question terms、query terms、intent、是否代码/引用/具体值/跨文件/对比。
- `CollectorScoringPredicates` 由 chat 层注入具体判断：term 是否覆盖 hit/text、模糊相关度、路径是否被显式提及、hit 是否包含具体值。
- `collector_score_hit()` 给单条 hit 生成 `collector_score` 和 `collector_notes`。
- `score_collected_hits()` 为 source grep、read mentioned files、LLM tool requested retrieval 等 collector 批量打分。
- `gate_query_hits_by_file()` 按 source_path 汇总 query 召回结果，输出 searched/accepted/rejected files，并把文件置信度写入 collector notes。
- `file_candidate_threshold()` 和 `file_candidate_confidence()` 统一维护“这个 query 搜到的文件是否值得进入证据链”的规则。

边界：

- collector scoring 不执行 retrieve，不读文件，不排序最终证据；它只负责“收集者视角”的自评和 query 文件级筛选。
- 具体语义判断仍由 chat 层和 focus/evidence helper 注入，避免 core 写入项目偏置。
- Web 前端的工具调用链路可以继续展示 `searched_files`、`accepted_files`、`rejected_files`，用于解释为什么某些 query 命中被丢弃。

退出目标：

- 后续每个 collector 都应显式产出 `collector_score` / `collector_notes` 或等价结构。
- 最终 ranking 不再需要猜测 collector 质量，而是直接消费 collector 自评。

## 收敛审计记录

进入收敛阶段后，不再默认新增 `agent_core` 模块。每个既有模块都按“是否减少重复、是否承载真实行为边界、是否便于测试关键策略、是否有独立生命周期”审计。

已精简：

- `agent_core.answer_display`：只有 `answer_output` 一个生产消费者，属于过薄展示 adapter。已合并进 `agent_core.answer_output`，避免 Web/API 输出结构分散在两个没有独立生命周期的模块中。
- `agent_core.adjacent_chunks`：已无生产调用，且当前检索策略改为候选文件升级到 `read_file_mirrors`；已删除模块、死包装和专用测试，避免旧 chunk 邻接路径继续污染架构判断。
- `agent_core.json_utils`：原本只是 20 行以内的 JSON 解析薄模块，实际属于 agent tool 协议；已合并进 `agent_protocol.parse_json_object()`，供 entry router、answer planning、storage planning 和 chat compose 统一使用。
- `agent_core.tool_requests`：原本只是 compose 工具请求 JSON 识别薄模块，且强依赖 `parse_agent_tool_requests()`；已合并进 `agent_protocol.tool_request_from_text()`，避免为了“core”命名保留无独立生命周期的文件。
- `agent_core.entry_intent`：只有 `agent_protocol` 一个生产消费者，且语义是入口工具协议枚举和 legacy action 映射；已合并进 `agent_protocol.py`，保留协议边界但删除无独立生命周期的模块。
- `chat_agent.py` 历史私有包装：已删除一批无生产调用、无测试直接依赖、只把参数原样转发给 core helper 的 `_is_greeting`、`_project_map_paths`、`_source_line_chunk_id` 等包装函数和对应 import。保留的包装函数必须承担当前工作区策略注入、兼容 API、trace 结构或错误边界，不能只是为了维持旧名字。
- `chat_agent.py` 旧工具协议副本：已删除无调用点的 `_legacy_agent_tool_specs()`、`_legacy_agent_tool_response_format()`、`_legacy_agent_tool_protocol_text()`，正式工具协议只保留在 `agent_protocol.py`。这些死代码里还包含不可达的历史乱码 return，继续保留会误导后续 prompt/协议维护。

已审计并保留：

- `agent_core.local_evidence_probe`：用于普通聊天/本地问答分流前的本地证据探测，解决“你好”不应检索、本地问题应进入检索的行为边界；保留。
- `agent_core.requested_files`：只处理 compose LLM 请求读取文件镜像时的 SQLite 路径解析，不读取正文也不判断证据是否足够；保留为工具请求执行边界。
- `agent_core.tool_loop_policy`：只维护工具循环预算，不判断 sufficiency；保留为防无限循环的安全边界。
- `agent_core.direct_retrieval`：承载旧 `search` / `send_file` action 的兼容执行路径，并统一“找到证据/候选文件”的直接响应；保留，避免把兼容分支散回主流程。
- `agent_core.storage_intent`：只识别“把 A 当作 B 搜索 / query expansion”这类可写入知识区的输入，并排除疑似 secret；保留为存储分流前的安全边界。
- `agent_core.progress_trace`：面向前端进程中心，负责压缩 tool_call 事件和回调分发；保留，避免把大证据正文直接推给 Web 进程流。
- `agent_core.line_range.strict_span_start_line`：已集中 ranking/fallback 里重复实现的严格 span 解析；宽松 `span_start_line` 只保留给 line-range 聚合使用，避免同名函数在不同模块里悄悄分叉。
- timing：最终结果的 `timing` 已显式包含 `request_total_ms`、`agent_total_ms`、`collection_ms`、`collector_sum_ms`、`file_read_ms`、`compose_ms`、`planning_llm_ms`、`compose_llm_ms` 和 `llm_ms`。其中 `llm_ms = planning_llm_ms + compose_llm_ms`；planning 分项覆盖 bootstrap/analyze/plan query 的模型调用，compose 分项覆盖 final compose 工具循环中的实际 `_compose_llm_answer` 调用累计耗时。
- secret 持久化边界：`secrets.json` 仍保留高权限完整值和低权限 masked 值；`context.sqlite` 与 `chat_traces.jsonl` 作为调试/上下文持久化出口，会对疑似 secret 文本做脱敏，避免绕过 secret store 的权限语义。
- benchmark 收敛：能力基准已恢复到 `135/135`，覆盖缺失符号不幻觉、PDF 页码级 citation、视频上传 pending、文件镜像读取、复杂 Office/压缩包/媒体检索和 Web API 安全边界。

偏置审计：

- 生产代码未发现项目领域词表、业务 broad 列表或用于“搜不到就硬扩展”的固定别名。
- `query_planning.knowledge_expansion_terms()` 只从动态根目录 `_agent_workspace/knowledge/query_expansions.json` 读取扩展规则；benchmark 和测试中的领域词只作为可控测试数据，不进入运行时默认知识。
- `entry_heuristics`、`query_planning` 和 `focus_terms` 中保留的中文/英文词表属于交互命令、停用词和低信号词过滤，用于语言 hygiene，不作为项目知识或领域偏置。

最终收敛审计：

| 退出项 | 当前证据 | 结论 |
| --- | --- | --- |
| 普通聊天不强制检索 | `entry_router`/`entry_heuristics`/`local_evidence_probe` 三段入口；benchmark `native_chat`；Web API 测试覆盖 `/api/chat` 普通聊天。 | 已完成 |
| 第一层 LLM 只分流本地问答或存储动作 | `agent_protocol.EntryIntent`、`entry_router.route_entry_with_llm()`、`test_agent_core_entry_intent.py`。 | 已完成 |
| 写入类请求分流到 memory/file/secret/knowledge，secret 不进公开 trace | `storage_plan`、`storage_executor`、`secrets.redact_secret_text()`、`test_web_api.py::test_web_chat_single_entry_routes_tools`。 | 已完成 |
| 本地问答带 citations，证据不足不猜测 | `answer_output.build_answer_result()`、fallback answer 测试、benchmark `missing_symbol_does_not_hallucinate_evidence`。 | 已完成 |
| 高相关文件读取 mirror/source，不停在 chunk 粗读 | `file_mirror_reader`、`source_file_reader`、`compose_context`；benchmark `focused_file_mirror_context_is_read`、`large_file_uses_focused_file_mirror_context`、`explicit_path_is_read_as_tool`。 | 已完成 |
| final answer LLM 发现缺文件时继续工具调用 | `compose_answer` prompt、`agent_runtime.run_agent_tool_loop()`、`test_compose_llm_owns_coverage_decision_before_supplementing`。 | 已完成 |
| 多文件问题不用固定证据数量结束 | `coverage_gate` advisory state、collector scoring、candidate coverage；相关 tests 和 benchmark 覆盖 comparison、inventory、multi-query。 | 已完成 |
| 前端展示自然语言、摘要工具时间线，JSON 折叠 | `web/static/assets/app.js` 中 `renderTimingChips`、`isToolJsonMessage`、进程中心渲染；`node --check` 通过。 | 已完成 |
| timing 覆盖请求总耗时、LLM、collector、文件读取、compose | `chat_agent` timing 字段、`web.app` 注入 `request_total_ms`、`tests/test_web_api.py` timing 断言。 | 已完成 |
| 领域偏置不写入代码 | `query_planning.knowledge_expansion_terms()` 只读 `_agent_workspace/knowledge/query_expansions.json`；生产代码扫描未发现固定业务 broad 列表；README/architecture 明确边界。 | 已完成 |
| 完成前精简机械拆分 | 已删除 `answer_display`、`adjacent_chunks`、`json_utils`、`tool_requests`、`entry_intent` 薄层，以及 `chat_agent.py` 死包装和旧协议副本。 | 已完成 |
| 归一化不纳入本轮重构，但失败可降级 | 本轮边界保留 normalizer；视频/媒体 LLM 失败标记为 `pending`；benchmark 覆盖视频和 normalized artifact integrity。 | 已完成 |

最终验证命令：

- `python -m pytest -q` -> `376 passed`
- `python -m search_agent.cli benchmark --json` -> `135/135 passed`
- `node --check src/search_agent/web/static/assets/app.js`
- 运行态 smoke：临时 workspace 执行 sync/index、CLI chat、HTTP `/api/chat`、`/api/capabilities`、`/api/files/tree`；返回 answer/citations/file tree 正常。
- 仓库数据审计：`git ls-files` 未跟踪 `data`、`.temp`、`config.toml`、`.env`、`context.sqlite`、`chat_traces`、`secrets.json`、`index.sqlite`、`__pycache__`、`.pytest_cache`。

## 运行拓扑复核

2026-06-12 收敛复核结论：总体链路遵循“单个 agent 做核心决策，检索多种并行”。

当前本地问答拓扑：

1. 入口层只决定 `direct_chat`、`local_answer_request`、`store_request`。
2. `local_answer_request` 进入一次 `agent_bootstrap` planning。bootstrap 可以同时给出 `analysis`、`queries` 和初始工具请求。
3. 如果 bootstrap 缺少 `analysis` 或 `queries`，只使用确定性 fallback 补齐，不再额外调用第二个 planning LLM。
4. 初始证据收集使用并行 collector：多 query retrieve、source grep、明确文件读取、候选文件 inspect、文件镜像读取等可以并行运行。
5. `coverage_check` 只作为 advisory trace 和 `coverage_state` 输入，不单独裁判是否够，也不单独触发补查 LLM。
6. final compose LLM 是最终核心决策者：证据足够则回答；证据不足且可通过工具补足时返回 `tool_requests` 继续检索。

本轮精简：

- 删除无生产调用的 `_llm_select_initial_tools()`。该函数代表旧的首轮工具调度补丁，继续保留会误导拓扑，让人以为 bootstrap 之外还有第二个 initial tool selector。
- bootstrap 缺字段时的 `_analyze_question()` / `_plan_queries()` 改为无 LLM fallback，避免同一 planning 阶段出现 bootstrap、analysis LLM、query planning LLM 三段串行决策。
- 新增回归测试锁定：bootstrap 只返回工具决策时，planning 阶段也只能发生一次 LLM 调用。

## 性能预期

v2 的性能目标不是让所有问题都更快，而是减少无效工作。

预期提升：

- 普通聊天：只走一次普通 LLM 回复，不启动本地检索。
- 简单本地问答：通常一轮并行召回、一次文件级读取、一次回答。
- 明确路径或文件名问题：优先走路径/文件名 collector，减少无关 FTS 扩散。
- 多文件总结：可能不一定更快，但应更完整、更稳定。
- 细节问题：通过文件级读取减少 chunk 截断和粗读导致的漏答。

非目标：

- 不承诺在最终回答模型本身很慢时，把模型推理时间消除。
- 不以牺牲证据完整性换取表面速度。
- 不用固定低轮次强行截断复杂问题。

安全边界：

- 仍需要防无限循环机制，但不能静默截断。达到无进展或预算边界时，必须在 trace 和最终答案中说明停止原因、已经尝试的工具和仍缺的证据。
