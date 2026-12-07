/**
 * API key contracts (roadmap 8.34.3 / 8.34.4). The engine side is specified
 * in the ADR "Admin API: runtime key management + admin frontend (8.34)".
 */

export type KeyRole = 'admin' | 'user';
export type KeyStatus = 'active' | 'revoked';

export interface KeyUsageSummary {
    requests: number;
    promptTokens: number;
    completionTokens: number;
    errors: number;
}

/** One API key as listed by `GET /v1/admin/keys`. Never carries the secret. */
export interface ApiKeyEntry {
    id: string;
    name: string;
    tenantId: string;
    role: KeyRole;
    status: KeyStatus;
    /** Display-only prefix, e.g. `sk-mimir-AbCd…`. */
    displayPrefix: string;
    /** True for keys from config `keys[]` — read-only, cannot be revoked via API. */
    pinned: boolean;
    createdAt: string;
    revokedAt?: string | null;
    lastUsedAt?: string | null;
    expiresAt?: string | null;
    usage?: KeyUsageSummary;
}

/** `POST /v1/admin/keys` body. */
export interface CreateKeyRequest {
    name: string;
    tenantId?: string;
    role?: KeyRole;
    expiresAt?: string;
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
    abortInFlight?: boolean;
    expiresAt?: string | null;
}

export interface KeyUsageBucket {
    hour: string;
    promptTokens: number;
    completionTokens: number;
    requests: number;
}

/** `GET /v1/admin/keys/{id}/usage`. */
export interface KeyUsageResponse {
    keyId: string;
    total: KeyUsageSummary;
    /** Hourly buckets, oldest first. */
    buckets: KeyUsageBucket[];
}
