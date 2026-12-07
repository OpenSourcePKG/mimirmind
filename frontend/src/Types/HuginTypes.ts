/** Hugin daemon + Net view contracts (roadmap 8.34.11, Hugin 7.2.7). */

/** Hugin's `engine_status` tool. */
export interface HuginDaemonStatus {
    resident: boolean;
    model: string;
    attach_socket: string;
    idle_seconds: number;
    idle_release_seconds: number;
    uptime_seconds: number;
    calls: number;
    releases: number;
}

/** `GET /v1/admin/hugin`. */
export interface HuginStatus {
    configured: boolean;
    reachable: boolean;
    /** A trace is running right now. */
    busy: boolean;
    socket?: string;
    daemon?: HuginDaemonStatus;
    error?: string;
}

/** `POST /v1/admin/trace` body. */
export interface TraceRequest {
    /** Prompt text; or `tokens` (token ids) for the step-by-step answer. */
    text?: string;
    tokens?: number[];
    /** Token index; negative counts from the end (default: last token). */
    position?: number;
    top_k?: number;
    attention?: boolean;
    /** Wrap the prompt as a user turn in the model's chat template (thinking off). */
    chat?: boolean;
}
