import type {ApiClient} from './ApiClient.js';
import type {SessionListResponse} from '../Types/SessionTypes.js';

export interface SessionHistoryQuery {
    key_id?: string;
    since?: string;
    limit?: number;
    cursor?: string;
}

/** Session routes (roadmap 8.34.6). Metadata only, never request content. */
export class SessionService {

    public constructor(private readonly api: ApiClient) {}

    public active(): Promise<SessionListResponse> {
        return this.api.get<SessionListResponse>('/v1/admin/sessions/active');
    }

    public history(query: SessionHistoryQuery = {}): Promise<SessionListResponse> {
        const params = new URLSearchParams();

        if (query.key_id) {
            params.set('key', query.key_id);
        }

        if (query.since) {
            params.set('since', query.since);
        }

        if (query.limit !== undefined) {
            params.set('limit', String(query.limit));
        }

        if (query.cursor) {
            params.set('cursor', query.cursor);
        }

        const qs = params.toString();

        return this.api.get<SessionListResponse>(`/v1/admin/sessions/history${qs === '' ? '' : `?${qs}`}`);
    }

}
