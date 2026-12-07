/** Number / byte / time formatting used across the tabs. */
export class Format {

    private static readonly numberFormat = new Intl.NumberFormat();

    public static int(n: number | undefined | null): string {
        return n === undefined || n === null ? '–' : Format.numberFormat.format(n);
    }

    public static bytes(n: number | undefined | null): string {
        if (n === undefined || n === null) {
            return '–';
        }

        const units = ['B', 'KiB', 'MiB', 'GiB', 'TiB'];
        let v = n;
        let i = 0;

        while (Math.abs(v) >= 1024 && i < units.length - 1) {
            v /= 1024;
            i++;
        }

        return `${v.toFixed(i === 0 ? 0 : 1)} ${units[i]}`;
    }

    public static time(iso: string | undefined | null): string {
        if (iso === undefined || iso === null || iso === '') {
            return '–';
        }

        const d = new Date(iso);

        return Number.isNaN(d.getTime()) ? iso : d.toLocaleString();
    }

    public static duration(fromIso: string, toIso?: string | null): string {
        const from = new Date(fromIso).getTime();
        const to = toIso ? new Date(toIso).getTime() : Date.now();
        const s = Math.max(0, Math.round((to - from) / 1000));

        if (s < 60) {
            return `${s} s`;
        }

        if (s < 3600) {
            return `${Math.floor(s / 60)} min ${s % 60} s`;
        }

        return `${Math.floor(s / 3600)} h ${Math.floor((s % 3600) / 60)} min`;
    }

    public static percent(n: number | undefined | null): string {
        return n === undefined || n === null ? '–' : `${n.toFixed(0)} %`;
    }

}
