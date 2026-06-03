# Search Agent

`search_agent` is a mixed-file normalization, retrieval, and cited QA agent.

It builds three artifacts:

- `normalized/`: readable Markdown mirrors.
- `normalized/attributes/*.attributes.json`: structured attributes, tags, OCR, symbols with line details, chunks, and media segments.
- `normalized/index.sqlite`: SQLite metadata + FTS index.

## CLI

```powershell
agent-kb sync SOURCE NORMALIZED --llm-normalize --env-file .env
agent-kb index NORMALIZED
agent-kb ask NORMALIZED "问题" --json
agent-kb chat NORMALIZED "帮我记一下 IMU 安装方向" --json
agent-kb inspect NORMALIZED --path some/file.py
agent-kb web --data-root data --env-file .env --api-token local-dev-token
agent-kb benchmark --json
```

Media LLM normalization is failure-tolerant: sync continues and records failed attributes for later retry.

## Web Console And API

The Web console is a static SPA that only talks to the REST API. The backend exposes OpenAPI at:

- Windows one-click start:

```powershell
.\start-web.ps1
```

Optional foreground mode for seeing logs directly:

```powershell
.\start-web.ps1 -Foreground
```

- `GET /openapi.json`
- `GET /docs`

Useful API endpoints:

- `GET /api/health`
- `GET /api/workspace`
- `GET /api/stats`
- `GET /api/capabilities`
- `POST /api/chat`
- `POST /api/ask`
- `POST /api/search`
- `GET /api/memory`
- `POST /api/memory`
- `POST /api/agent-files`
- `POST /api/uploads`
- `GET /api/secrets`
- `GET /api/public/secrets`
- `GET /api/inspect?path=...`
- `GET /api/files/tree?kind=source|normalized&path=...`
- `GET /api/files/node?kind=source|normalized&path=...`
- `PUT /api/files/node`
- `POST /api/jobs` with `type: "sync" | "index" | "benchmark"`
- `GET /api/jobs`

By default, run the service on `127.0.0.1`. If `--api-token` is set, `/api/*` requests must send:

```http
Authorization: Bearer local-dev-token
```

`agent-kb web` defaults to an isolated data workspace: originals live under `data/files/`, while Markdown mirrors, attributes, memory, secrets, upload indexes, and `index.sqlite` live under `data/normalized/`. This keeps the application codebase out of the knowledge-base file tree. `/api/workspace` returns the shared `data_root` and `files_root` when both roots are siblings, and the Web service refuses nested `source_root` / `normalized_root` configurations so the mirror cannot be scanned as source by accident. Older `data/source/` workspaces are migrated to `data/files/` on Web startup when no explicit `--source-root` is supplied. You can still override both roots with `--source-root` and `--normalized-root` for tests or migration as long as they remain separate directories.

`POST /api/chat` is the compact main interface. Its first tool call is `select_entry`, which chooses `native_chat`, `file_qa`, `storage`, `send_file`, or `search_only`. `native_chat` answers directly without retrieval; `file_qa` runs the multi-step evidence loop (`analyze_question -> project_map -> plan_queries -> expand_queries -> retrieve... -> read_mentioned_files -> list_candidate_files -> read_adjacent_chunks -> aggregate_evidence? -> rank_evidence -> verify_evidence -> read_evidence -> compose_answer`). The request may include an optional `history` array with recent `{role, content, result}` items; contextual follow-ups such as "where is it defined?" are resolved through a `conversation_context` tool call before retrieval. The Web chat panel also supports staged drag-and-drop uploads: files are shown as pending attachments first, then clicking Send uploads them through `POST /api/uploads` together with the text message. Uploaded originals are stored under `data/files/_agent_workspace/uploads/originals/`, then normalized into `data/normalized/` and indexed. The richer Web tabs remain available for inspection and operations.

Domain-specific or project-biased search knowledge must live in the knowledge area, not in production code. Query expansion rules can be stored at `normalized/_agent_workspace/knowledge/query_expansions.json` or `normalized/_agent_workspace/files/knowledge/query_expansions.json` as JSON such as `{"query_expansions":[{"triggers":["领域词"],"terms":["symbol_or_search_term"]}]}`. The same knowledge can also be taught through chat with messages like "以后把 夹爪 当作 gripper 搜索". The code only loads these rules and combines them with LLM-planned queries, project symbols, paths, and generic keyword/ngram extraction.

Optional WebSearch can be enabled with `WEB_SEARCH_ENABLED=true` and `WEB_SEARCH_PROVIDER=duckduckgo`. When the chat request sets `use_web_search: true`, the agent adds a `web_search` tool call during query expansion, exposes `web_citations`, and passes web snippets to the final LLM answer as external evidence. Web results are not written into the mirror or SQLite index, and private-looking questions are blocked from WebSearch.

The regression suite and `agent-kb benchmark` include a 95% pass gate over mixed retrieval, project-code retrieval, conversation-history follow-up resolution, natural-language query expansion, user-taught query-expansion knowledge, full multi-query search budget execution, live read-only source grep before resync, live source line-range and mentioned-file reading before resync, explicit mentioned-file reading, exact line-range reading, adjacent chunk context reading, structured manifest/attributes inspection for candidate files, large-file local chunking, normalized artifact integrity, stale mirror pruning after source deletion, project dotfile config indexing while hiding dot-directories, project-map inspection, multi-language code symbol/import extraction, runtime/test/config evidence priority, code implementation snippet answers, call-site/reference answers, file inventory answers, directory inventory answers, symbol/import inventory answers, config key/value and nested config-path direct answers, manifest metadata noise handling, stale-document conflict ranking, evidence verification, safe read-only validation commands, chat routing, memory, secret isolation, upload, source read-only protection, mirror editing, standard capability-contract reporting, video import/search, SRT/VTT subtitle timeline search, HTML visible-text/link/table extraction, ZIP archive entry/config search, ZIP-embedded DOCX/XLSX/PDF search, Jupyter notebook markdown/code/output search, and PDF/DOCX/DOC/RTF/PPTX/XLSX/XLS/CSV/TSV search, including page-level PDF citations, PDF link annotation extraction, PDF metadata/outline extraction, Office OOXML metadata and alt-text extraction, scanned-PDF visual/OCR fallback when LLM normalization is enabled, code symbol definition answers with file/line evidence, runtime-to-test coverage questions, no-hallucination behavior for missing symbols, weekly-report count aggregation inside a single file, Markdown front matter/heading/task/link structure extraction, DOCX table/header/footer/footnote/comment/hyperlink content, Word/Excel question answering with citations, image OCR/visual metadata search and question answering with media citations, real MP4 5-second frame sampling when ffmpeg is available, RTF and legacy Word fallback extraction, PPTX slide/notes/table/hyperlink content, multi-sheet XLSX workbooks, mixed XLSX cell types, XLSX formulas without cached values, XLSX comments/notes, sparse XLSX cell coordinate preservation, XLSX hyperlink extraction, XLSX merged-cell context preservation, XLSX defined-name/table structure evidence, binary legacy XLS workbooks, and delimited table evidence. Current benchmark scope is reported by `/api/capabilities` and is derived from the benchmark case list.

Do not expose an unauthenticated instance on a public network. Source files are read-only through the API; only normalized `.md`, `.json`, and `.txt` mirror files are editable.
