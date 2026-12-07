import {ApiError} from '../Api/ApiError.js';
import {Dom} from './Dom.js';
import {Icons} from './Icons.js';

/**
 * Base class for one dashboard tab. TabHost owns the button + panel; the
 * tab renders into `body` and may poll while visible (`pollMs > 0`).
 *
 * New tabs (Heimdall profiler 8.3, Rune status 7.7, …) subclass this and
 * register in AdminApp — no other wiring needed.
 */
export abstract class Tab {

    public abstract readonly id: string;
    public abstract readonly title: string;

    /** Auto-refresh interval while the tab is visible; 0 = manual only. */
    protected readonly pollMs: number = 0;

    protected readonly body: HTMLElement = Dom.el('div', {class: 'tab-body'});
    private readonly errorBox: HTMLElement = Dom.el('p', {class: 'error', hidden: true});
    private readonly panel: HTMLElement = Dom.el('div', {class: 'tab-panel', role: 'tabpanel', hidden: true});
    private timer: number | null = null;
    private loading = false;

    /** Build the panel once (header + error box + body). Called by TabHost. */
    public mount(): HTMLElement {
        const refresh = Dom.button('Refresh', 'secondary', () => void this.refresh());

        refresh.prepend(Icons.get('refresh', 15));
        const header = Dom.el('div', {class: 'tab-header'}, Dom.el('h2', {}, this.title), ...this.headerActions(), refresh);

        this.panel.id = `tab-panel-${this.id}`;
        this.panel.append(header, this.errorBox, this.body);

        return this.panel;
    }

    public show(): void {
        this.panel.hidden = false;
        void this.refresh();

        if (this.pollMs > 0 && this.timer === null) {
            this.timer = window.setInterval(() => void this.refresh(), this.pollMs);
        }
    }

    public hide(): void {
        this.panel.hidden = true;

        if (this.timer !== null) {
            window.clearInterval(this.timer);
            this.timer = null;
        }
    }

    /** Reload data and re-render. Overlapping refreshes are skipped. */
    public async refresh(): Promise<void> {
        if (this.loading) {
            return;
        }

        this.loading = true;

        try {
            await this.load();
            this.clearError();
        } catch (err) {
            this.showError(err);
        } finally {
            this.loading = false;
        }
    }

    /** Fetch + render. Throw to show the error box. */
    protected abstract load(): Promise<void>;

    /** Extra buttons next to Refresh. */
    protected headerActions(): HTMLElement[] {
        return [];
    }

    protected showError(err: unknown): void {
        if (err instanceof ApiError && err.notAvailable) {
            this.errorBox.textContent = 'This engine build does not provide this route yet (roadmap 8.34).';
        } else {
            this.errorBox.textContent = err instanceof Error ? err.message : String(err);
        }

        this.errorBox.hidden = false;
    }

    protected clearError(): void {
        this.errorBox.textContent = '';
        this.errorBox.hidden = true;
    }

}
