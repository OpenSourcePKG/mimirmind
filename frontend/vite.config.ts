import {defineConfig, loadEnv, type UserConfig} from 'vite';
import {resolve} from 'node:path';

/**
 * Vite config for the MimirMind admin UI (roadmap 8.34.8).
 *
 * Production: the engine serves the built `dist/` under `/admin/` itself,
 * so the SPA talks to `/v1/*` same-origin and the admin session cookie
 * (8.34.5) just works. Hence `base: '/admin/'`.
 *
 * Development: `npm run dev` proxies `/v1`, `/health` and `/metrics` to
 * `MIMIR_BACKEND_URL` (frontend/.env or process env). The engine serves a
 * self-signed certificate by default, so the dev proxy does not verify TLS.
 */
export default defineConfig(({command, mode}): UserConfig => {
    const env = loadEnv(mode, __dirname, '');
    const backend = (process.env.MIMIR_BACKEND_URL ?? env.MIMIR_BACKEND_URL ?? '').replace(/\/+$/u, '');

    if (command === 'serve' && backend === '') {
        console.warn('[admin] MIMIR_BACKEND_URL is not set — API calls in dev will fail.');
    }

    const target = {target: backend || 'https://localhost:8080', changeOrigin: true, secure: false};

    return {
        root: resolve(__dirname),
        base: '/admin/',
        server: {
            host: true,
            port: 5175,
            strictPort: true,
            proxy: {
                '/v1': target,
                '/health': target,
                '/metrics': target
            }
        },
        build: {
            outDir: 'dist',
            emptyOutDir: true,
            // Never ship sourcemaps — the engine serves this build to anyone
            // who can reach /admin/.
            sourcemap: false,
            rollupOptions: {
                output: {
                    // jsNGraph (8.34.11/12) in its own immutable chunk: it
                    // changes far less often than the admin code.
                    manualChunks: (id: string): string | undefined =>
                        id.includes('/node_modules/jsngraph/') ? 'jsngraph' : undefined
                }
            }
        }
    };
});
