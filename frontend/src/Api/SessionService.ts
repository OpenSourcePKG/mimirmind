import type {ApiClient} from './ApiClient.js';
import type {ActiveSessionsResponse, SessionEntry, SessionHistoryResponse} from '../Types/SessionTypes.js';

export interface SessionHistoryQuery {
    key_id?: string;
    since?: string;
    limit?: number;
    cursor?: number;
}

/** Session routes (roadmap 8.34.6). Metadata only, never request content. */
export class SessionService {

    public constructor(private readonly api: ApiClient) {}

    public active(): Promise<ActiveSessionsResponse> {
        return this.api.get<ActiveSessionsResponse>('/v1/admin/sessions/active');
    }

    public history(query: SessionHistoryQuery = {}): Promise<SessionHistoryResponse> {
        const params = new URLSearchParams();

        if (query.key_id) {
            params.set('key_id', query.key_id);
        }

        if (query.since) {
            params.set('since', query.since);
        }

        if (query.limit !== undefined) {
            params.set('limit', String(query.limit));
        }

        if (query.cursor !== undefined) {
            params.set('cursor', String(query.cursor));
        }

        const qs = params.toString();

        return this.api.get<SessionHistoryResponse>(`/v1/admin/sessions/history${qs === '' ? '' : `?${qs}`}`);
    }

    public get(sessionId: string): Promise<SessionEntry> {
        return this.api.get<SessionEntry>(`/v1/admin/sessions/${encodeURIComponent(sessionId)}`);
    }

}
