/**
 * Session contracts (roadmap 8.34.6).
 *
 * Session = one API key in active use (decision 8.34.1): it opens with the
 * key's first request and closes after the idle timeout. Metadata only —
 * prompts and completions are never stored (privacy).
 */

/** Progress snapshot of a running request (from the engine's request tracker). */
export interface LiveSnapshot {
    request_id: string;
    streaming: boolean;
    elapsed_ms: number;
    prompt_tokens: number;
    prefill: {blocks_done: number; blocks_total: number; elapsed_ms: number; done: boolean};
    decode: {tokens_emitted: number; max_new_tokens: number};
    energy_joules?: number;
}

export type RequestStatus = 'running' | 'ok' | 'failed' | 'aborted' | 'cancelled';

/** One chat request inside a session (metadata only). */
export interface SessionRequest {
    request_id: string;
    model: string;
    stream: boolean;
    started_at: string;
    status: RequestStatus;
    duration_ms: number | null;
    ttft_ms: number | null;
    prompt_tokens: number;
    completion_tokens: number;
    finish_reason: string | null;
    live?: LiveSnapshot;
}

export interface SessionEntry {
    session_id: string;
    key_id: string;
    key_name: string;
    tenant_id: string;
    started_at: string;
    last_activity_at: string;
    ended_at: string | null;
    duration_seconds: number;
    api_calls: number;
    requests: number;
    running_requests: number;
    prompt_tokens: number;
    completion_tokens: number;
    errors: number;
    models: string[];
    /** Newest first; present on active sessions and the single-session route. */
    requests_detail?: SessionRequest[];
    active?: boolean;
}

/** `GET /v1/admin/sessions/active`. */
export interface ActiveSessionsResponse {
    idle_timeout_seconds: number;
    sessions: SessionEntry[];
}

/** `GET /v1/admin/sessions/history` — `next_cursor` is the next offset or null. */
export interface SessionHistoryResponse {
    sessions: SessionEntry[];
    next_cursor: number | null;
}
