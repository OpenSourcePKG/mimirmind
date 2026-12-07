import type {ApiClient} from './ApiClient.js';
import type {HuginOutputs} from 'jsngraph/netview';
import type {HuginStatus, TraceRequest} from '../Types/HuginTypes.js';

/** Net view routes (roadmap 8.34.11): Hugin daemon status and one-prompt traces. Admin-only. */
export class HuginService {

    public constructor(private readonly api: ApiClient) {}

    public status(): Promise<HuginStatus> {
        return this.api.get<HuginStatus>('/v1/admin/hugin');
    }

    /** Runs one forward in Hugin; the first call after idle also attaches to the weights. */
    public trace(req: TraceRequest): Promise<HuginOutputs> {
        return this.api.post<HuginOutputs>('/v1/admin/trace', req);
    }

}
