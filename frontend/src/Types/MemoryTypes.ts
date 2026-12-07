/** `GET /v1/system/memory` (8.16). Sections a backend cannot provide carry `available: false`. */

export interface ByteCounter {
    live_bytes: number;
    peak_bytes: number;
}

export interface MemoryModel {
    id: string;
    title?: string;
    role?: string;
    default?: boolean;
    in_generative_pool?: boolean;
    weight_bytes?: number;
    kv?: {serving_active?: boolean; bytes?: number};
}

export interface BuddyOrder {
    order: number;
    block_bytes: number;
    free_blocks: number;
}

export interface MemoryResponse {
    allocator_categories?: Record<string, ByteCounter>;
    device?: {available: boolean; total_bytes?: number; used_bytes?: number; free_bytes?: number};
    external?: {available: boolean; bytes?: number; basis?: string; note?: string};
    fragmentation?: {available: boolean; reason?: string};
    host?: {
        available: boolean;
        process?: {rss_bytes?: number; pss_bytes?: number; anonymous_bytes?: number};
        system?: {mem_total_bytes?: number; mem_available_bytes?: number; mem_free_bytes?: number};
        fragmentation?: {
            buddy_free_bytes?: number;
            largest_free_contiguous_bytes?: number;
            free_blocks_by_order?: BuddyOrder[];
            note?: string;
        };
    };
    models?: {
        available: boolean;
        mode?: string;
        capacity?: number;
        resident?: MemoryModel[];
        weights_reconciliation?: {
            allocator_weights_bytes?: number;
            attributed_bytes?: number;
            unattributed_bytes?: number;
            note?: string;
        };
    };
}
