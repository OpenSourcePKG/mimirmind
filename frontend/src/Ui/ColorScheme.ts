export type Scheme = 'dark' | 'light';
export type SchemePreference = Scheme | 'auto';

/**
 * Page colour scheme: follows the OS unless the viewer picked light or dark
 * (remembered per browser). Sets `data-theme` on <html> for the CSS tokens;
 * jsNGraph views take the resolved scheme via `watch`.
 */
export class ColorScheme {

    private static readonly query = window.matchMedia('(prefers-color-scheme: dark)');
    private static readonly storageKey = 'mimirmind.admin.theme';
    private static readonly listeners: ((scheme: Scheme) => void)[] = [];
    private static pref: SchemePreference = ColorScheme.load();

    public static init(): void {
        ColorScheme.query.addEventListener('change', () => {
            if (ColorScheme.pref === 'auto') {
                ColorScheme.notify();
            }
        });
        ColorScheme.applyAttr();
    }

    public static current(): Scheme {
        if (ColorScheme.pref !== 'auto') {
            return ColorScheme.pref;
        }

        return ColorScheme.query.matches ? 'dark' : 'light';
    }

    public static preference(): SchemePreference {
        return ColorScheme.pref;
    }

    /** auto → light → dark → auto. */
    public static cycle(): SchemePreference {
        const next: SchemePreference = ColorScheme.pref === 'auto' ? 'light' : ColorScheme.pref === 'light' ? 'dark' : 'auto';

        ColorScheme.pref = next;

        try {
            window.localStorage.setItem(ColorScheme.storageKey, next);
        } catch {
            // storage blocked: the choice lasts for this page only
        }

        ColorScheme.applyAttr();
        ColorScheme.notify();

        return next;
    }

    /** Calls `apply` whenever the resolved scheme may have changed. */
    public static watch(apply: (scheme: Scheme) => void): void {
        ColorScheme.listeners.push(apply);
    }

    private static notify(): void {
        const scheme = ColorScheme.current();

        for (const fn of ColorScheme.listeners) {
            fn(scheme);
        }
    }

    private static applyAttr(): void {
        const root = document.documentElement;

        if (ColorScheme.pref === 'auto') {
            delete root.dataset.theme;
        } else {
            root.dataset.theme = ColorScheme.pref;
        }
    }

    private static load(): SchemePreference {
        try {
            const v = window.localStorage.getItem(ColorScheme.storageKey);

            return v === 'light' || v === 'dark' ? v : 'auto';
        } catch {
            return 'auto';
        }
    }

}
