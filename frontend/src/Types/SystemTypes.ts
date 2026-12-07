/** System load contracts (roadmap 8.34.7). */

export interface SystemSample {
    t: string;
    gpu_util_pct?: number;
    gpu_temp_c?: number;
    gpu_power_w?: number;
    gpu_clock_mhz?: number;
    cpu_load_pct?: number;
    ram_used_bytes?: number;
    ram_total_bytes?: number;
    vram_used_bytes?: number;
    slots_busy?: number;
    slots_total?: number;
    queue_depth?: number;
    decode_tok_s?: number;
    prefill_tok_s?: number;
}

/** `GET /v1/admin/system/timeseries`. */
export interface SystemTimeseriesResponse {
    interval_ms: number;
    samples: SystemSample[];
}
