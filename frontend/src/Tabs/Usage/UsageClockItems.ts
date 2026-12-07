import type {DayClockItem} from 'jsngraph/widget';
import type {ApiKeyEntry, KeyUsageResponse} from '../../Types/KeyTypes.js';

/**
 * Today's token use per key as DayClock arcs (8.34.12): consecutive hours
 * with requests merge into one arc labelled with the key and its tokens.
 * Pure (no DOM) so it is easy to reason about.
 */
export class UsageClockItems {

    private static readonly hourMs = 3_600_000;

    public static build(keys: ApiKeyEntry[], usage: KeyUsageResponse[], now: Date, colors: (i: number) => string): DayClockItem[] {
        const dayStart = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
        const items: DayClockItem[] = [];

        usage.forEach((u, i) => {
            const key = keys.find((k) => k.id === u.key_id);
            const name = key?.name ?? u.key_id;
            let start: number | null = null;
            let end = 0;
            let tokens = 0;
            let requests = 0;
            const flush = (): void => {
                if (start !== null) {
                    items.push({
                        id: `${u.key_id}@${start}`, start: new Date(start), end: new Date(Math.min(end, now.getTime())),
                        label: `${name} · ${UsageClockItems.compact(tokens)} tok · ${requests} req`, color: colors(i)
                    });
                }

                start = null;
                tokens = 0;
                requests = 0;
            };

            for (const b of u.buckets) {
                const t = Date.parse(b.hour);

                if (t + UsageClockItems.hourMs <= dayStart || b.requests === 0) {
                    flush();
                    continue;
                }

                if (start === null || t !== end) {
                    flush();
                    start = Math.max(t, dayStart);
                }

                end = t + UsageClockItems.hourMs;
                tokens += b.prompt_tokens + b.completion_tokens;
                requests += b.requests;
            }

            flush();
        });

        return items;
    }

    private static compact(n: number): string {
        if (n >= 1_000_000) {
            return `${(n / 1_000_000).toFixed(1)}M`;
        }

        return n >= 1000 ? `${(n / 1000).toFixed(1)}k` : String(n);
    }

}
