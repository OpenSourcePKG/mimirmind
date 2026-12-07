import type {ApiClient} from './ApiClient.js';
import type {LogSource, LogsResponse} from '../Types/LogTypes.js';

/** Live log route (roadmap 8.34.13). Admin-only. */
export class LogService {

    public constructor(private readonly api: ApiClient) {}

    /** `after` = 0: the newest `limit` lines; then pass `next` to follow. */
    public get(source: LogSource, after: number, limit = 1000): Promise<LogsResponse> {
        return this.api.get<LogsResponse>(`/v1/admin/logs?source=${source}&after=${after}&limit=${limit}`);
    }

}
