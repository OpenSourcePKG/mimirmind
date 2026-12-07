import {ApiError} from '../Api/ApiError.js';
import type {LogService} from '../Api/LogService.js';
import type {LogLine, LogSource} from '../Types/LogTypes.js';
import {Dom} from '../Ui/Dom.js';
import {Tab} from '../Ui/Tab.js';
import {LogLineView} from './Logs/LogLineView.js';
import type {LogLevel} from './Logs/LogLineView.js';

interface Entry {
    line: LogLine | null;   // null: marker
    level: LogLevel;
    text: string;
}

/**
 * Live logs (8.34.13): the engine's stdout/stderr (exactly what docker logs
 * shows) or the Hugin daemon's log, followed once a second. Live only: the
 * engine records while this tab polls and drops everything otherwise, so
 * the view starts empty when opened. Filter by level and text, pause,
 * follow the end.
 */
export class LogsTab extends Tab {

    public readonly id = 'logs';
    public readonly title = 'Logs';
    protected override readonly pollMs = 1000;

    private static readonly keep = 2000;

    private readonly source: HTMLSelectElement = Dom.el('select', {},
        Dom.el('option', {value: 'engine'}, 'Engine'), Dom.el('option', {value: 'hugin'}, 'Hugin'));
    private readonly minLevel: HTMLSelectElement = Dom.el('select', {},
        Dom.el('option', {value: 'trace'}, 'All'), Dom.el('option', {value: 'info'}, 'Info +'),
        Dom.el('option', {value: 'warn'}, 'Warn +'), Dom.el('option', {value: 'error'}, 'Error'));
    private readonly filter: HTMLInputElement = Dom.el('input', {type: 'search', placeholder: 'Filter text', class: 'log-filter'});
    private readonly follow: HTMLInputElement = Dom.el('input', {type: 'checkbox', checked: true});
    private readonly pauseBtn: HTMLButtonElement;
    private readonly info: HTMLElement = Dom.el('span', {class: 'muted'});
    private readonly view: HTMLElement = Dom.el('div', {class: 'log-view', role: 'log', 'aria-live': 'off'});
    private entries: Entry[] = [];
    private cursor = 0;
    private paused = false;

    public constructor(private readonly logs: LogService) {
        super();
        this.pauseBtn = Dom.button('Pause', 'secondary', () => this.togglePause());
        this.source.addEventListener('change', () => this.reset());
        this.minLevel.addEventListener('change', () => this.renderAll());
        this.filter.addEventListener('input', () => this.renderAll());
        this.view.addEventListener('scroll', () => {
            const atEnd = this.view.scrollHeight - this.view.scrollTop - this.view.clientHeight < 24;

            this.follow.checked = atEnd;
        });
        this.body.append(
            Dom.el('div', {class: 'log-tools'},
                Dom.el('label', {}, Dom.el('span', {}, 'Source'), this.source),
                Dom.el('label', {}, Dom.el('span', {}, 'Level'), this.minLevel),
                this.filter,
                Dom.el('label', {class: 'log-follow'}, this.follow, Dom.el('span', {}, 'Follow')),
                this.pauseBtn,
                Dom.button('Clear view', 'secondary', () => {
                    this.entries = [];
                    this.renderAll();
                }),
                this.info),
            this.view);
    }

    protected async load(): Promise<void> {
        if (this.paused) {
            return;
        }

        const src = this.source.value as LogSource;
        let res;

        try {
            res = await this.logs.get(src, this.cursor);
        } catch (err) {
            if (err instanceof ApiError && err.status === 409) {
                this.info.textContent = 'Hugin is busy with a trace — its log continues afterwards.';

                return;
            }

            throw err;
        }

        if (src !== this.source.value) {
            return;   // source switched while the request ran
        }

        if (!res.enabled) {
            this.info.textContent = 'Log capture is off on this engine (server.admin.logLines = 0).';

            return;
        }

        const added: Entry[] = [];

        if (this.cursor === 0 && this.entries.length === 0 && res.lines.length === 0) {
            this.info.textContent = 'Live from now on — the engine keeps no log while nobody watches.';
        }

        if (res.truncated && this.cursor !== 0) {
            added.push({line: null, level: 'plain', text: '… older lines dropped out of the engine buffer'});
        }

        for (const line of res.lines) {
            added.push({line, level: LogLineView.level(line.text), text: line.text});
        }

        this.cursor = res.next;
        this.append(added);
        this.info.textContent = `${this.entries.length} lines`;
    }

    private reset(): void {
        this.entries = [];
        this.cursor = 0;
        this.view.replaceChildren();
        void this.refresh();
    }

    private togglePause(): void {
        this.paused = !this.paused;
        this.pauseBtn.textContent = this.paused ? 'Resume' : 'Pause';
    }

    private visible(e: Entry): boolean {
        if (e.line === null) {
            return true;
        }

        const needle = this.filter.value.trim().toLowerCase();

        return LogLineView.atLeast(e.level, this.minLevel.value as LogLevel)
            && (needle === '' || e.text.toLowerCase().includes(needle));
    }

    private node(e: Entry): HTMLElement {
        return e.line === null ? LogLineView.marker(e.text) : LogLineView.render(e.line, e.level);
    }

    private append(added: Entry[]): void {
        if (added.length === 0) {
            return;
        }

        this.entries.push(...added);

        if (this.entries.length > LogsTab.keep) {
            this.entries.splice(0, this.entries.length - LogsTab.keep);
            this.renderAll();

            return;
        }

        this.view.append(...added.filter((e) => this.visible(e)).map((e) => this.node(e)));
        this.scrollIfFollowing();
    }

    private renderAll(): void {
        this.view.replaceChildren(...this.entries.filter((e) => this.visible(e)).map((e) => this.node(e)));
        this.scrollIfFollowing();
    }

    private scrollIfFollowing(): void {
        if (this.follow.checked) {
            this.view.scrollTop = this.view.scrollHeight;
        }
    }

}
