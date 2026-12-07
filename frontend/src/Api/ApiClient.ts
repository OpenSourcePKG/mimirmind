import {ApiError} from './ApiError.js';

export type HttpMethod = 'GET' | 'POST' | 'PATCH' | 'DELETE';

/**
 * JSON client for the engine's HTTP API.
 *
 * Same-origin only: in production the engine serves this UI under
 * `/admin/`, in development Vite proxies `/v1` to the engine. The cookie
 * session (8.34.5) therefore needs no CORS. While the engine has no login
 * route, a bearer token can be set — it lives in this object only and is
 * never written to browser storage.
 */
export class ApiClient {

    private bearerToken: string | null = null;
    private unauthorizedHandler: (() => void) | null = null;

    public setBearerToken(token: string | null): void {
        this.bearerToken = token;
    }

    /** Called on every 401 outside the login call (session expired / key revoked). */
    public onUnauthorized(handler: () => void): void {
        this.unauthorizedHandler = handler;
    }

    public get<T>(path: string): Promise<T> {
        return this.request<T>('GET', path);
    }

    public post<T>(path: string, body?: unknown): Promise<T> {
        return this.request<T>('POST', path, body);
    }

    public patch<T>(path: string, body: unknown): Promise<T> {
        return this.request<T>('PATCH', path, body);
    }

    public delete<T>(path: string): Promise<T> {
        return this.request<T>('DELETE', path);
    }

    private async request<T>(method: HttpMethod, path: string, body?: unknown): Promise<T> {
        const headers: Record<string, string> = {Accept: 'application/json'};

        if (this.bearerToken !== null) {
            headers.Authorization = `Bearer ${this.bearerToken}`;
        }

        if (method !== 'GET') {
            // CSRF guard the engine requires on mutating admin calls (8.34.5).
            headers['X-Mimir-Admin'] = '1';
        }

        const init: RequestInit = {method, headers, credentials: 'same-origin'};

        if (body !== undefined) {
            headers['Content-Type'] = 'application/json';
            init.body = JSON.stringify(body);
        }

        const response = await fetch(path, init);
        const parsed = ApiClient.parseBody(await response.text());

        if (!response.ok) {
            if (response.status === 401 && !path.startsWith('/v1/admin/login')) {
                this.unauthorizedHandler?.();
            }

            throw new ApiError(ApiError.messageFrom(parsed, response.status), response.status, parsed);
        }

        return parsed as T;
    }

    private static parseBody(text: string): unknown {
        if (text === '') {
            return null;
        }

        try {
            return JSON.parse(text);
        } catch {
            return text;
        }
    }

}
