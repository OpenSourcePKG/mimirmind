/** System load contracts (roadmap 8.34.7). */

export interface SystemSample {
    t: string;
    gpuUtilPct?: number;
    gpuTempC?: number;
    gpuPowerW?: number;
    gpuClockMhz?: number;
    cpuLoadPct?: number;
    ramUsedBytes?: number;
    ramTotalBytes?: number;
    vramUsedBytes?: number;
    slotsBusy?: number;
    slotsTotal?: number;
    queueDepth?: number;
    decodeTokS?: number;
    prefillTokS?: number;
}

/** `GET /v1/admin/system/timeseries`. */
export interface SystemTimeseriesResponse {
    intervalMs: number;
    samples: SystemSample[];
}
