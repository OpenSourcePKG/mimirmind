import type {ApiClient} from './ApiClient.js';
import type {SystemTimeseriesResponse} from '../Types/SystemTypes.js';

/** System routes: live status, memory breakdown, tenants and the load history (8.34.7). */
export class SystemService {

    public constructor(private readonly api: ApiClient) {}

    public status(): Promise<Record<string, unknown>> {
        return this.api.get<Record<string, unknown>>('/v1/system/status');
    }

    /** Categorized RAM/VRAM breakdown (8.16). Admin-only. */
    public memory(): Promise<Record<string, unknown>> {
        return this.api.get<Record<string, unknown>>('/v1/system/memory');
    }

    /** Per-tenant usage totals (existing route). Admin-only. */
    public tenants(): Promise<Record<string, unknown>> {
        return this.api.get<Record<string, unknown>>('/v1/admin/tenants');
    }

    public timeseries(windowSeconds: number): Promise<SystemTimeseriesResponse> {
        return this.api.get<SystemTimeseriesResponse>(`/v1/admin/system/timeseries?window=${windowSeconds}`);
    }

}
