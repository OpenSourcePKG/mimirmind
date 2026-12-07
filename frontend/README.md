# MimirMind Admin UI

Operator frontend for the engine's admin API (roadmap 8.34): API keys
(create / block / delete), token usage per key, active sessions + session
history (metadata only), system load and memory breakdown.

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
