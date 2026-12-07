import type {ApiClient} from './ApiClient.js';
import type {ModelsResponse} from '../Types/ModelTypes.js';

/** Model routes (roadmap 8.34.10). Admin-only. */
export class ModelService {

    public constructor(private readonly api: ApiClient) {}

    public list(): Promise<ModelsResponse> {
        return this.api.get<ModelsResponse>('/v1/admin/models');
    }

}
