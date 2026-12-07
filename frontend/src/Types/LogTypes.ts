/** Live log view (roadmap 8.34.13). Memory only on the engine side. */

export type LogSource = 'engine' | 'hugin';

export interface LogLine {
    seq: number;
    /** Capture time, unix ms. */
    t: number;
    stream: 'stdout' | 'stderr';
    text: string;
}

/** `GET /v1/admin/logs?source=&after=&limit=`. */
export interface LogsResponse {
    source: LogSource;
    /** false: the engine runs without log capture (server.admin.logLines = 0). */
    enabled: boolean;
    lines: LogLine[];
    /** Pass back as `after` to get only newer lines. */
    next: number;
    oldest: number;
    /** `after` was older than the ring: lines in between are gone. */
    truncated: boolean;
}
