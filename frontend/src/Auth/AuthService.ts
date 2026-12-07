import {ApiError} from '../Api/ApiError.js';
import type {ApiClient} from '../Api/ApiClient.js';
import type {AuthState, LoginResponse} from '../Types/AuthTypes.js';

/**
 * Admin login with an admin API key.
 *
 * Preferred: `POST /v1/admin/login` (8.34.5) — the engine validates the key
 * and sets an HttpOnly session cookie; the key is dropped here.
 *
 * Fallback (engine without the login route answers 404): keep the key in
 * memory and send it as a bearer token. It is checked against an
 * admin-only route first, so a non-admin key is rejected at the login
 * form. A reload logs out on purpose — the key is never persisted.
 */
export class AuthService {

    private state: AuthState | null = null;

    public constructor(private readonly api: ApiClient) {}

    public get current(): AuthState | null {
        return this.state;
    }

    public async login(adminKey: string): Promise<AuthState> {
        this.api.setBearerToken(null);

        try {
            const res = await this.api.post<LoginResponse>('/v1/admin/login', {key: adminKey});

            this.state = {mode: 'cookie', label: res.key_name};

            return this.state;
        } catch (err) {
            if (!(err instanceof ApiError) || !err.notAvailable) {
                throw err;
            }
        }

        this.api.setBearerToken(adminKey);

        try {
            await this.api.get<unknown>('/v1/admin/tenants');
        } catch (err) {
            this.api.setBearerToken(null);
            throw err;
        }

        this.state = {mode: 'bearer', label: `${adminKey.slice(0, 12)}…`};

        return this.state;
    }

    /** Restore a cookie session after a reload. Null when not logged in. */
    public async resume(): Promise<AuthState | null> {
        try {
            const res = await this.api.get<LoginResponse>('/v1/admin/session');

            this.state = {mode: 'cookie', label: res.key_name};
        } catch {
            this.state = null;
        }

        return this.state;
    }

    public async logout(): Promise<void> {
        if (this.state?.mode === 'cookie') {
            try {
                await this.api.post<unknown>('/v1/admin/logout');
            } catch {
                // Session already gone server-side — nothing left to do.
            }
        }

        this.api.setBearerToken(null);
        this.state = null;
    }

    /** Drop local state without calling the engine (after a 401). */
    public forget(): void {
        this.api.setBearerToken(null);
        this.state = null;
    }

}
