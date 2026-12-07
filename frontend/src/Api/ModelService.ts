import type {ApiClient} from './ApiClient.js';
import type {ModelArchitecture} from '../Types/ArchitectureTypes.js';
import type {ModelsResponse} from '../Types/ModelTypes.js';
import type {ModelSettings} from '../Types/SettingsTypes.js';

/** Model routes (roadmap 8.34.10, 8.34.12, 8.34.14). Admin-only. */
export class ModelService {

    public constructor(private readonly api: ApiClient) {}

    public list(): Promise<ModelsResponse> {
        return this.api.get<ModelsResponse>('/v1/admin/models');
    }

    /** Shape of a resident chat model (404 for other tasks and pool slots). */
    public architecture(id: string): Promise<ModelArchitecture> {
        return this.api.get<ModelArchitecture>(`/v1/admin/models/${encodeURIComponent(id)}/architecture`);
    }

    /** Effective settings of a resident chat model (8.34.14). */
    public settings(id: string): Promise<ModelSettings> {
        return this.api.get<ModelSettings>(`/v1/admin/models/${encodeURIComponent(id)}/settings`);
    }

}
