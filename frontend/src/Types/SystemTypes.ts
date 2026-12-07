/**
 * System load contracts (roadmap 8.34.7). Every metric is optional — a
 * field is absent when its source is missing (no GPU, no batcher, first
 * sample has no rates). Buckets are averages over `interval_ms`.
 */

export interface SystemSample {
    /** ISO time of the newest sample in the bucket. */
    t: string;
    gpu_util_pct?: number;
    gpu_temp_c?: number;
    gpu_power_w?: number;
    gpu_clock_mhz?: number;
    cpu_load_pct?: number;
    ram_used_bytes?: number;
    ram_total_bytes?: number;
    vram_used_bytes?: number;
    vram_total_bytes?: number;
    /** In-flight requests of the default batcher / its capacity. */
    slots_busy?: number;
    slots_total?: number;
    decode_tok_s?: number;
    prefill_tok_s?: number;
}

/** `GET /v1/admin/system/timeseries?window=&max_points=`. */
export interface SystemTimeseriesResponse {
    /** Width of one returned bucket. */
    interval_ms: number;
    /** Raw sampling interval of the engine (5 s). */
    sample_interval_ms: number;
    window_seconds: number;
    samples: SystemSample[];
}
