# MimirMind Admin UI

Operator frontend for the engine's admin API (roadmap 8.34): API keys
(create / block / delete), token usage per key, active sessions + session
history (metadata only), live logs, a live topology, served/loaded models with their
architecture, the Net view of one prompt's run through the model, system
load and memory breakdown.

The graphics come from [jsNGraph](https://github.com/stefanwerfling/jsNGraph),
a pinned git dependency (`package.json`; to update, change the commit and
run `npm install`): `NetView` (Net view), `ModelView` (architecture in the
Models tab), `NGraph` (Topology), `TimeSeriesChart` / `BarChart` (System
load, Token usage) and `DayClock` (today's use per key). It ends up in its
own `jsngraph-*.js` chunk.

Vite + vanilla TypeScript, no framework. One class per file, folders by
concern:

| Folder | Content |
|---|---|
| `src/App/` | `AdminApp` — composition root (services, tabs, login switch) |
| `src/Api/` | `ApiClient`, `ApiError`, one service class per route group |
| `src/Auth/` | `AuthService` — admin login (cookie session, bearer fallback) |
| `src/Ui/` | `Dom`, `Format`, `Tab`, `TabHost`, `Dialog`, `LoginView`, … |
| `src/Tabs/` | one `Tab` subclass per page; dialogs of a tab in a subfolder |
| `src/Types/` | API contracts (interfaces only) |

New pages (Heimdall profiler 8.3, Rune status 7.7, …) subclass `Ui/Tab`
and are registered in `AdminApp.createTabs()`.

## Development

```bash
cd frontend
cp .env.example .env        # set MIMIR_BACKEND_URL
npm install
npm run dev                 # http://localhost:5175/admin/
```

The dev server proxies `/v1`, `/health` and `/metrics` to the engine.
Routes the engine does not provide yet (planned 8.34 steps) answer 404;
the tabs show a hint instead of failing.

## Build

```bash
npm run build               # typecheck + dist/
```

The engine serves `dist/` under `/admin/` (8.34.8), so the UI talks to
the API same-origin and the admin session cookie needs no CORS. It looks
for the build in `server.admin.uiDir`, else in
`/usr/local/share/mimirmind/admin` (where the Docker image puts it),
`<binary-dir>/../share/mimirmind/admin` or `<binary-dir>/admin`.
`server.admin.ui: false` turns the UI off.

## Net view and Hugin

The Net view does not run the model in the engine. The engine forwards
`POST /v1/admin/trace` to a Hugin daemon (roadmap 7.2.7) on a Unix socket:

```json
"server": {"admin": {"hugin": {"socket": "/run/mimirmind/hugin.sock", "timeoutSeconds": 300}}}
```

```bash
hugin --model <checkpoint> --attach <models[].sharedWeights socket> \
      --listen /run/mimirmind/hugin.sock --idle-release-seconds 600
```

The daemon starts empty. The first trace attaches it to the serving
engine's weight arena (no second copy, about 10 GiB working set), and
after `--idle-release-seconds` without a call it drops that again. One
trace runs at a time; a second one gets 409. Without the daemon the tab
still draws the default chat model's shape and accepts a Hugin `trace`
JSON file (drop it on the view).

## Net view as chat

"As chat" wraps the prompt as one user turn in the model's chat template
(thinking off) before the trace, so the trace shows the first token of
the model's answer instead of a plain continuation of the text. A trace is
always a single forward pass: it explains one next token.

"Next token" / "Run" step the answer: each step traces the previous
input's token ids plus the token it predicted (greedy), via `tokens` on
`POST /v1/admin/trace`, until a stop token (EOS / end of turn, flagged
`stop` by Hugin) or the run length. Click a token to show the trace that
produced it; only the 12 newest traces stay in the browser, older ones are
re-traced on click.

## Live logs

The Logs tab follows `GET /v1/admin/logs?source=engine|hugin&after=<seq>`
once a second. The engine tees its own stdout and stderr through a pipe;
the original output is passed on unchanged, so `docker logs` shows exactly
what it showed before. The view is live only: lines are kept (at most
`server.admin.logLines`, default 1000, `0` turns the capture off) only
while the tab polls; 15 s without a reader frees the buffer and new lines
are dropped, so the tab starts empty when opened. The Hugin daemon keeps
its own ring with the same rule and answers through its `logs` tool (409
while a trace runs). Like traces, the route needs auth enabled and an
admin key.

## Security notes

- The admin key is never written to browser storage. `POST /v1/admin/login`
  exchanges it for an HttpOnly, SameSite=Strict session cookie (8 h
  absolute, 30 min idle, in engine memory only — a restart signs out).
  Revoking or demoting the key ends its sessions. Five failed logins
  from one address within 5 minutes block that address (429).
  Engines without the login route fall back to holding the key in
  memory as a bearer token; a reload signs out.
- The cookie is only accepted on `/v1/admin/*`, `/v1/system/*` and
  `/metrics`, never on inference routes.
- Mutating calls send `X-Mimir-Admin: 1`; the engine rejects cookie
  requests without it (CSRF guard).
- The engine sends a strict Content-Security-Policy, `X-Frame-Options:
  DENY` and `nosniff` for everything under `/admin/`.
- All engine strings are inserted as text nodes, never as HTML.
- No sourcemaps in the production build.
