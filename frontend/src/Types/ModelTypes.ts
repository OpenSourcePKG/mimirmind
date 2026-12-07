/** Served / loaded models (roadmap 8.34.10). */

export type ModelTask = 'chat' | 'embed' | 'rerank' | 'decide' | 'systemone' | 'transcribe' | 'speak';

export interface ModelEntry {
    id: string;
    title: string;
    task: ModelTask;
    /** Default chat model (requests without `model` go here). */
    default: boolean;
    /** Resident in memory right now (pool mode: false until materialized). */
    loaded: boolean;
    context_tokens: number | null;
    weights_bytes: number | null;
    /** Paged KV cache held by a serving-class chat model. */
    kv_resident_bytes: number | null;
    serving_active: boolean;
    /** Chat models only (0 for other tasks). */
    running_requests: number;
    requests_since_boot: number;
}

/** `GET /v1/admin/models`. */
export interface ModelsResponse {
    started_at: string;
    pool_mode: boolean;
    default_model: string | null;
    loaded_count: number;
    weights_bytes: number;
    models: ModelEntry[];
}
