import type {SessionService} from '../Api/SessionService.js';
import type {SessionEntry, SessionRequest} from '../Types/SessionTypes.js';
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
    private historyCursor: number | null = null;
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
                    s.key_name, s.tenant_id, Format.duration(s.started_at),
                    Format.int(s.requests), `${Format.int(s.prompt_tokens)} / ${Format.int(s.completion_tokens)}`,
                    s.models.join(', '), SessionsTab.liveList(s.requests_detail ?? [])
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
        this.historyCursor = page.next_cursor ?? null;
        this.moreBtn.hidden = this.historyCursor === null;
        this.historyBox.replaceChildren(this.historyRows.length === 0
            ? Dom.el('p', {class: 'muted'}, 'No sessions recorded yet.')
            : Dom.table(['Key', 'Tenant', 'Start', 'Duration', 'Requests', 'Tokens (in / out)', 'Errors', 'Models'],
                this.historyRows.map((s) => [
                    s.key_name, s.tenant_id, Format.time(s.started_at), Format.duration(s.started_at, s.ended_at ?? s.last_activity_at),
                    Format.int(s.requests), `${Format.int(s.prompt_tokens)} / ${Format.int(s.completion_tokens)}`,
                    Format.int(s.errors), s.models.join(', ')
                ])));
    }

    private static liveList(requests: SessionRequest[]): Node {
        const running = requests.filter((r) => r.status === 'running');

        if (running.length === 0) {
            return Dom.el('span', {class: 'muted'}, 'idle');
        }

        return Dom.el('ul', {class: 'live-list'}, ...running.map((r) => Dom.el('li', {}, SessionsTab.progress(r))));
    }

    private static progress(r: SessionRequest): string {
        const live = r.live;

        if (live === undefined) {
            return `${r.model} · queued`;
        }

        const phase = live.prefill.done
            ? `decode ${live.decode.tokens_emitted}/${live.decode.max_new_tokens}`
            : `prefill ${live.prefill.blocks_done}/${live.prefill.blocks_total}`;

        return `${r.model} · ${phase} · ${(live.elapsed_ms / 1000).toFixed(1)} s`;
    }

}
