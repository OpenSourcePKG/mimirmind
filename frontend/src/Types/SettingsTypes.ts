/** `GET /v1/admin/models/{id}/settings` (roadmap 8.34.14). */

export interface ServingSettings {
    substrate: 'slab' | 'paged';
    max_batch: number;
    slot_context_tokens: number | null;
    prefill_chunk: number | null;
    prefill_max_rows: number | null;
    kv_dtype: string;
    kv_bytes_per_token: number | null;
    shared_kv_pool: boolean;
    cross_slot_prefix: boolean;
    kv_block_size?: number;
    kv_usable_blocks?: number;
    kv_free_blocks?: number;
}

export interface ModelSettings {
    id: string;
    architecture: string;
    backend: string;
    serving_class: boolean;
    engine_kv_dtype: string;
    context: {
        engine_max_tokens: number | null;
        trained_tokens: number | null;
        rope_scaling: string | null;
        rope_scaling_factor: number;
        sliding_window: number | null;
    };
    /** null when the model has no continuous-batching session. */
    serving: ServingSettings | null;
    sampling: Record<string, number | boolean>;
    chat: {
        jinja_renderer: boolean;
        has_chat_template: boolean;
        template_uses_think: boolean | null;
        tool_defs_structured_xml: boolean | null;
        tool_call_parser: string;
    };
    /** Engine-wide MIMIRMIND_* flags (credential-like names are never sent). */
    env: {name: string; value: string}[];
}
