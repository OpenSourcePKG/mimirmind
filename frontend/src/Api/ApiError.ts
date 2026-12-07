/** Error raised by ApiClient for every non-2xx answer. */
export class ApiError extends Error {

    public readonly status: number;
    public readonly body: unknown;

    public constructor(message: string, status: number, body: unknown = null) {
        super(message);
        this.name = 'ApiError';
        this.status = status;
        this.body = body;
    }

    /** The route does not exist on this engine build (a planned 8.34 route). */
    public get notAvailable(): boolean {
        return this.status === 404;
    }

    /** Pull the message out of the engine's OpenAI-style `{error: {message}}` body. */
    public static messageFrom(body: unknown, status: number): string {
        if (typeof body === 'object' && body !== null && 'error' in body) {
            const err = (body as {error: unknown}).error;

            if (typeof err === 'object' && err !== null && 'message' in err) {
                return String((err as {message: unknown}).message);
            }

            if (typeof err === 'string') {
                return err;
            }
        }

        return `HTTP ${status}`;
    }

}
