/**
 * Session contracts (roadmap 8.34.6).
 *
 * Session = one API key in active use (decision 8.34.1): it opens with the
 * key's first request and closes after the idle timeout. Metadata only —
 * prompts and completions are never stored (privacy).
 */

/** A request currently running inside an active session. */
export interface LiveRequest {
    request_id: string;
    model: string;
    phase: string;
    prefill_done: number;
    prefill_total: number;
    decode_done: number;
    decode_total: number;
    tokens_per_second?: number;
    slot?: number;
}

export interface SessionEntry {
    session_id: string;
    key_id: string;
    key_name: string;
    tenant_id: string;
    started_at: string;
    last_activity_at: string;
    ended_at?: string | null;
    requests: number;
    prompt_tokens: number;
    completion_tokens: number;
    errors: number;
    models: string[];
    live?: LiveRequest[];
}

/** `GET /v1/admin/sessions/active` and `/v1/admin/sessions/history`. */
export interface SessionListResponse {
    sessions: SessionEntry[];
    next_cursor?: string | null;
}
