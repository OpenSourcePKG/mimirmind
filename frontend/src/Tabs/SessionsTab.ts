import type {SessionService} from '../Api/SessionService.js';
import type {LiveRequest, SessionEntry} from '../Types/SessionTypes.js';
import {Dom} from '../Ui/Dom.js';
import {Format} from '../Ui/Format.js';
import {Tab} from '../Ui/Tab.js';

/**
 * Active sessions (keys in use right now, live requests polled) and the
 * session history (8.34.6). Metadata only — no prompts or completions.
 */
export class SessionsTab extends Tab {

    public readonly id = 'sessions';
    public readonly title = 'Sessions';
    protected override readonly pollMs = 2000;

    private static readonly historyPageSize = 50;

    private readonly activeBox: HTMLElement = Dom.el('div', {});
    private readonly historyBox: HTMLElement = Dom.el('div', {});
    private readonly moreBtn: HTMLButtonElement;
    private historyCursor: string | null = null;
    private historyRows: SessionEntry[] = [];
    private historyLoaded = false;

    public constructor(private readonly sessions: SessionService) {
        super();
        this.moreBtn = Dom.button('Load more', 'secondary', () => void this.loadHistory(false));
        this.body.append(
            Dom.el('h3', {}, 'Active'), this.activeBox,
            Dom.el('h3', {}, 'History'), this.historyBox, this.moreBtn);
    }

    protected override headerActions(): HTMLElement[] {
        return [Dom.button('Reload history', 'secondary', () => void this.loadHistory(true))];
    }

    protected async load(): Promise<void> {
        const active = await this.sessions.active();

        this.activeBox.replaceChildren(active.sessions.length === 0
            ? Dom.el('p', {class: 'muted'}, 'No key is active right now.')
            : Dom.table(['Key', 'Tenant', 'Since', 'Requests', 'Tokens (in / out)', 'Models', 'Running'],
                active.sessions.map((s) => [
                    s.keyName, s.tenantId, Format.duration(s.startedAt),
                    Format.int(s.requests), `${Format.int(s.promptTokens)} / ${Format.int(s.completionTokens)}`,
                    s.models.join(', '), SessionsTab.liveList(s.live ?? [])
                ])));

        // History is not polled — load once, then on demand.
        if (!this.historyLoaded) {
            await this.loadHistory(true);
        }
    }

    private async loadHistory(reset: boolean): Promise<void> {
        if (reset) {
            this.historyCursor = null;
            this.historyRows = [];
        }

        const page = await this.sessions.history({
            limit: SessionsTab.historyPageSize,
            cursor: this.historyCursor ?? undefined
        });

        this.historyLoaded = true;
        this.historyRows = this.historyRows.concat(page.sessions);
        this.historyCursor = page.nextCursor ?? null;
        this.moreBtn.hidden = this.historyCursor === null;
        this.historyBox.replaceChildren(this.historyRows.length === 0
            ? Dom.el('p', {class: 'muted'}, 'No sessions recorded yet.')
            : Dom.table(['Key', 'Tenant', 'Start', 'Duration', 'Requests', 'Tokens (in / out)', 'Errors', 'Models'],
                this.historyRows.map((s) => [
                    s.keyName, s.tenantId, Format.time(s.startedAt), Format.duration(s.startedAt, s.endedAt ?? s.lastActivityAt),
                    Format.int(s.requests), `${Format.int(s.promptTokens)} / ${Format.int(s.completionTokens)}`,
                    Format.int(s.errors), s.models.join(', ')
                ])));
    }

    private static liveList(live: LiveRequest[]): Node {
        if (live.length === 0) {
            return Dom.el('span', {class: 'muted'}, 'idle');
        }

        return Dom.el('ul', {class: 'live-list'}, ...live.map((r) => Dom.el('li', {},
            `${r.model} · ${r.phase} · prefill ${r.prefillDone}/${r.prefillTotal} · decode ${r.decodeDone}/${r.decodeTotal}`,
            r.tokensPerSecond !== undefined ? ` · ${r.tokensPerSecond.toFixed(1)} tok/s` : '')));
    }

}
