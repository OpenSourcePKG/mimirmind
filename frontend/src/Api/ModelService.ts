import type {ApiClient} from './ApiClient.js';
import type {ModelArchitecture} from '../Types/ArchitectureTypes.js';
import type {ModelsResponse} from '../Types/ModelTypes.js';

/** Model routes (roadmap 8.34.10, 8.34.12). Admin-only. */
export class ModelService {

    public constructor(private readonly api: ApiClient) {}

    public list(): Promise<ModelsResponse> {
        return this.api.get<ModelsResponse>('/v1/admin/models');
    }

    /** Shape of a resident chat model (404 for other tasks and pool slots). */
    public architecture(id: string): Promise<ModelArchitecture> {
        return this.api.get<ModelArchitecture>(`/v1/admin/models/${encodeURIComponent(id)}/architecture`);
    }

}
