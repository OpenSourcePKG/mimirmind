/**
 * Session contracts (roadmap 8.34.6).
 *
 * Session = one API key in active use (decision 8.34.1): it opens with the
 * key's first request and closes after the idle timeout. Metadata only —
 * prompts and completions are never stored (privacy).
 */

/** A request currently running inside an active session. */
export interface LiveRequest {
    requestId: string;
    model: string;
    phase: string;
    prefillDone: number;
    prefillTotal: number;
    decodeDone: number;
    decodeTotal: number;
    tokensPerSecond?: number;
    slot?: number;
}

export interface SessionEntry {
    sessionId: string;
    keyId: string;
    keyName: string;
    tenantId: string;
    startedAt: string;
    lastActivityAt: string;
    endedAt?: string | null;
    requests: number;
    promptTokens: number;
    completionTokens: number;
    errors: number;
    models: string[];
    live?: LiveRequest[];
}

/** `GET /v1/admin/sessions/active` and `/v1/admin/sessions/history`. */
export interface SessionListResponse {
    sessions: SessionEntry[];
    nextCursor?: string | null;
}
