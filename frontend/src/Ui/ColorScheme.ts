/** The page follows the OS colour scheme; jsNGraph views take it as 'dark' | 'light'. */
export class ColorScheme {

    private static readonly query = window.matchMedia('(prefers-color-scheme: dark)');

    public static current(): 'dark' | 'light' {
        return ColorScheme.query.matches ? 'dark' : 'light';
    }

    /** Calls `apply` whenever the OS scheme flips. */
    public static watch(apply: (scheme: 'dark' | 'light') => void): void {
        ColorScheme.query.addEventListener('change', () => apply(ColorScheme.current()));
    }

}
