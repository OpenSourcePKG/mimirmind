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
the API same-origin and the admin session cookie needs no CORS.

## Security notes

- The admin key is never written to browser storage. With the engine's
  login route (8.34.5) it is exchanged for an HttpOnly session cookie;
  without it the key is held in memory only and a reload signs out.
- Mutating calls send `X-Mimir-Admin: 1` (CSRF guard on the engine side).
- All engine strings are inserted as text nodes, never as HTML.
- No sourcemaps in the production build.
