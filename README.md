# Search Agent

`search_agent` is a mixed-file normalization, retrieval, and cited QA agent.

It builds three artifacts:

- `normalized/`: readable Markdown mirrors.
- `normalized/attributes/*.attributes.json`: structured attributes, tags, OCR, symbols, chunks, and media segments.
- `normalized/index.sqlite`: SQLite metadata + FTS index.

## CLI

```powershell
agent-kb sync SOURCE NORMALIZED --llm-normalize --env-file .env
agent-kb index NORMALIZED
agent-kb ask NORMALIZED "问题" --json
agent-kb chat NORMALIZED "帮我记一下 IMU 安装方向" --json
agent-kb inspect NORMALIZED --path some/file.py
agent-kb web --source-root SOURCE --normalized-root NORMALIZED --env-file .env --api-token local-dev-token
```

Media LLM normalization is failure-tolerant: sync continues and records failed attributes for later retry.

## Web Console And API

The Web console is a static SPA that only talks to the REST API. The backend exposes OpenAPI at:

- `GET /openapi.json`
- `GET /docs`

Useful API endpoints:

- `GET /api/health`
- `GET /api/workspace`
- `GET /api/stats`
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
- `POST /api/jobs`
- `GET /api/jobs`

By default, run the service on `127.0.0.1`. If `--api-token` is set, `/api/*` requests must send:

```http
Authorization: Bearer local-dev-token
```

`POST /api/chat` is the compact main interface. It routes a single message to answer, search, send-file lookup, memory save, agent-file save, or secret save. The Web chat panel also supports staged drag-and-drop uploads: files are shown as pending attachments first, then clicking Send uploads them through `POST /api/uploads` together with the text message. Uploaded originals are stored under `normalized/_agent_workspace/uploads/originals/`, then normalized and indexed without writing to the source tree. The richer Web tabs remain available for inspection and operations.

Do not expose an unauthenticated instance on a public network. Source files are read-only through the API; only normalized `.md`, `.json`, and `.txt` mirror files are editable.
