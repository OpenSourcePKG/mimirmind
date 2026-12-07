/** Admin login contracts (roadmap 8.34.5). */

/** `POST /v1/admin/login` / `GET /v1/admin/session` answer. The cookie carries the session. */
export interface LoginResponse {
    /** Absent when the engine runs with auth disabled. */
    key_id?: string;
    key_name: string;
    /** End of the absolute session lifetime (8 h); null when auth is off. */
    expires_at: string | null;
}

/**
 * cookie: engine session cookie after `/v1/admin/login`.
 * bearer: fallback for engines without the login route — the admin key is
 * held in memory only and sent as `Authorization: Bearer`.
 */
export type AuthMode = 'cookie' | 'bearer';

export interface AuthState {
    mode: AuthMode;
    label: string;
}
