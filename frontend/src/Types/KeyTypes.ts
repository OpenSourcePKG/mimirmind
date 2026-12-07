/**
 * API key contracts (roadmap 8.34.3 / 8.34.4). The engine side is specified
 * in the ADR "Admin API: runtime key management + admin frontend (8.34)".
 */

export type KeyRole = 'admin' | 'user';
export type KeyStatus = 'active' | 'revoked';

export interface KeyUsageSummary {
    requests: number;
    prompt_tokens: number;
    completion_tokens: number;
    errors: number;
    /** 429 quota + 503 overload sheds. */
    rejected: number;
}

/** One API key as listed by `GET /v1/admin/keys`. Never carries the secret. */
export interface ApiKeyEntry {
    id: string;
    name: string;
    tenant_id: string;
    role: KeyRole;
    status: KeyStatus;
    /** Display-only prefix, e.g. `sk-mimir-AbCd…`. */
    display_prefix: string;
    /** True for keys from config `keys[]` — read-only, cannot be revoked via API. */
    pinned: boolean;
    created_at: string;
    revoked_at?: string | null;
    last_used_at?: string | null;
    expires_at?: string | null;
    /** Chat requests of this key running right now. */
    inflight_requests?: number;
    /** Per-key usage totals (8.34.4); null until the key was first used. */
    usage?: KeyUsageSummary | null;
}

/** `POST /v1/admin/keys` body. */
export interface CreateKeyRequest {
    name: string;
    tenant_id?: string;
    role?: KeyRole;
    expires_at?: string;
}

/** `POST /v1/admin/keys` answer — the only time the plaintext secret is returned. */
export interface CreateKeyResponse {
    key: ApiKeyEntry;
    secret: string;
}

/** `PATCH /v1/admin/keys/{id}` body. */
export interface UpdateKeyRequest {
    name?: string;
    status?: KeyStatus;
    /** With `status: 'revoked'`: also cancel the key's in-flight requests (admin checkbox). */
    abort_in_flight?: boolean;
    expires_at?: string | null;
}

/** `PATCH /v1/admin/keys/{id}` answer. */
export interface UpdateKeyResponse {
    key: ApiKeyEntry;
    /** Requests stopped by `abort_in_flight`. */
    aborted_requests: number;
}

export interface KeyUsageBucket {
    hour: string;
    prompt_tokens: number;
    completion_tokens: number;
    requests: number;
}

/** `GET /v1/admin/keys/{id}/usage?hours=N` (default 168, max 720). */
export interface KeyUsageResponse {
    key_id: string;
    hours: number;
    total: KeyUsageSummary & {energy_joules: number; last_used_at: string | null};
    /** Hourly buckets, oldest first. */
    buckets: KeyUsageBucket[];
}
