import type {ApiClient} from './ApiClient.js';
import type {
    ApiKeyEntry,
    CreateKeyRequest,
    CreateKeyResponse,
    KeyUsageResponse,
    UpdateKeyRequest
} from '../Types/KeyTypes.js';

/** API key management routes (roadmap 8.34.3 / 8.34.4). */
export class KeyService {

    public constructor(private readonly api: ApiClient) {}

    public async list(): Promise<ApiKeyEntry[]> {
        const res = await this.api.get<{keys: ApiKeyEntry[]}>('/v1/admin/keys');

        return res.keys;
    }

    public create(req: CreateKeyRequest): Promise<CreateKeyResponse> {
        return this.api.post<CreateKeyResponse>('/v1/admin/keys', req);
    }

    public update(id: string, req: UpdateKeyRequest): Promise<ApiKeyEntry> {
        return this.api.patch<ApiKeyEntry>(`/v1/admin/keys/${encodeURIComponent(id)}`, req);
    }

    public revoke(id: string, abortInFlight: boolean): Promise<ApiKeyEntry> {
        return this.update(id, {status: 'revoked', abortInFlight});
    }

    public unrevoke(id: string): Promise<ApiKeyEntry> {
        return this.update(id, {status: 'active'});
    }

    public remove(id: string): Promise<void> {
        return this.api.delete<void>(`/v1/admin/keys/${encodeURIComponent(id)}`);
    }

    public usage(id: string): Promise<KeyUsageResponse> {
        return this.api.get<KeyUsageResponse>(`/v1/admin/keys/${encodeURIComponent(id)}/usage`);
    }

}
