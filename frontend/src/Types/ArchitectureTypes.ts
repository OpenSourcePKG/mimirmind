/** `GET /v1/admin/models/{id}/architecture` (roadmap 8.34.12). Sizes only. */
export interface ModelArchitecture {
    id: string;
    architecture: string;
    d_model: number;
    blocks: number;
    heads: number;
    kv_heads: number;
    head_dim: number;
    ffn: number;
    context: number;
    /** 0 = dense. */
    experts: number;
    experts_per_token: number;
    expert_ffn: number;
    shared_expert_ffn: number;
    sliding_window: number;
    /** Per block: 'full' | 'linear' | 'sliding' | 'global'. */
    block_kinds: string[];
    kv_heads_per_block?: number[];
}
