import type {ModelService} from '../../Api/ModelService.js';
import type {ModelSettings} from '../../Types/SettingsTypes.js';
import {Dom, type DomChild} from '../../Ui/Dom.js';
import {Format} from '../../Ui/Format.js';

type Row = [string, DomChild, string?];

/**
 * Effective settings of one resident chat model below the models table
 * (8.34.14): context, KV substrate, batching caps, sampling defaults,
 * chat template / tool parser and the engine's MIMIRMIND_* flags.
 */
export class SettingsPanel {

    public readonly element: HTMLElement = Dom.el('section', {class: 'arch-panel', hidden: true});
    private readonly heading: HTMLElement = Dom.el('h3', {});
    private readonly content: HTMLElement = Dom.el('div', {class: 'set-grid'});
    private readonly error: HTMLElement = Dom.el('p', {class: 'error', hidden: true});
    private shownId: string | null = null;

    public constructor(private readonly models: ModelService) {
        this.element.append(
            Dom.el('div', {class: 'arch-header'}, this.heading,
                Dom.button('Reload', 'secondary', () => void this.reload()),
                Dom.button('Close', 'secondary', () => this.close())),
            this.error, this.content);
    }

    public get currentId(): string | null {
        return this.shownId;
    }

    public async open(id: string, title: string): Promise<void> {
        this.element.hidden = false;
        this.heading.textContent = `Settings · ${title}`;
        this.shownId = id;
        await this.reload();
        this.element.scrollIntoView({behavior: 'smooth', block: 'nearest'});
    }

    public close(): void {
        this.element.hidden = true;
        this.shownId = null;
    }

    private async reload(): Promise<void> {
        if (this.shownId === null) {
            return;
        }

        this.error.hidden = true;

        try {
            this.render(await this.models.settings(this.shownId));
        } catch (err) {
            this.error.textContent = err instanceof Error ? err.message : String(err);
            this.error.hidden = false;
        }
    }

    private render(s: ModelSettings): void {
        const c = s.context;
        const v = s.serving;
        const cards: HTMLElement[] = [
            SettingsPanel.card('Model', [
                ['Architecture', s.architecture],
                ['Backend', s.backend],
                ['Serving class', SettingsPanel.flag(s.serving_class)]
            ]),
            SettingsPanel.card('Context', [
                ['Per request (engine)', SettingsPanel.tokens(c.engine_max_tokens)],
                ['Per slot (serving)', SettingsPanel.tokens(v?.slot_context_tokens ?? null)],
                ['Model trained for', SettingsPanel.tokens(c.trained_tokens)],
                ['RoPE scaling', c.rope_scaling === null ? 'none' : `${c.rope_scaling} ×${c.rope_scaling_factor}`],
                ['Sliding window', SettingsPanel.tokens(c.sliding_window)]
            ])
        ];

        if (v === null) {
            cards.push(SettingsPanel.card('Serving', [['Batching', 'off — single session'],
                ['KV cache', s.engine_kv_dtype]]));
        } else {
            const rows: Row[] = [
                ['Substrate', v.substrate],
                ['Slots (max batch)', Format.int(v.max_batch)],
                ['KV dtype', Dom.el('span', {class: 'badge'}, v.kv_dtype)],
                ['KV per token', v.kv_bytes_per_token === null ? '—' : Format.bytes(v.kv_bytes_per_token)],
                ['KV per full slot', v.kv_bytes_per_token === null || v.slot_context_tokens === null
                    ? '—' : Format.bytes(v.kv_bytes_per_token * v.slot_context_tokens)],
                ['Prefill chunk', SettingsPanel.tokens(v.prefill_chunk)],
                ['Prefill rows max', SettingsPanel.tokens(v.prefill_max_rows)],
                ['Shared KV pool', SettingsPanel.flag(v.shared_kv_pool)],
                ['Cross-slot prefix', SettingsPanel.flag(v.cross_slot_prefix)]
            ];

            if (v.substrate === 'paged') {
                rows.push(['KV blocks', `${Format.int(v.kv_free_blocks)} free of ${Format.int(v.kv_usable_blocks)}`
                    + ` (${Format.int(v.kv_block_size)} tokens each)`]);
            }

            cards.push(SettingsPanel.card('Serving', rows));
        }

        cards.push(
            SettingsPanel.card('Sampling defaults', Object.entries(s.sampling).map(([k, val]) =>
                [SettingsPanel.label(k), typeof val === 'boolean' ? SettingsPanel.flag(val) : SettingsPanel.num(val)] as Row),
            'Used when a request does not set its own value.'),
            SettingsPanel.card('Chat template', [
                ['Jinja renderer', SettingsPanel.flag(s.chat.jinja_renderer)],
                ['Template in checkpoint', SettingsPanel.flag(s.chat.has_chat_template)],
                ['Uses <think>', SettingsPanel.tri(s.chat.template_uses_think)],
                ['Tool defs as XML', SettingsPanel.tri(s.chat.tool_defs_structured_xml)],
                ['Tool-call parser', s.chat.tool_call_parser]
            ]),
            SettingsPanel.card('Engine flags', s.env.length === 0
                ? [['—', 'no MIMIRMIND_* flags set']]
                : s.env.map((e) => [e.name.replace(/^MIMIRMIND_/, ''), Dom.el('code', {}, e.value)] as Row),
            'Process-wide environment (all models). Secret-looking names are hidden.'));

        this.content.replaceChildren(...cards);
    }

    private static card(title: string, rows: Row[], note?: string): HTMLElement {
        const dl = Dom.el('dl', {class: 'set-list'});

        for (const [k, val] of rows) {
            Dom.append(dl, [Dom.el('dt', {}, k), Dom.el('dd', {}, val)]);
        }

        return Dom.el('div', {class: 'mem-card'}, Dom.el('h3', {}, title), dl,
            note === undefined ? null : Dom.el('p', {class: 'muted set-note'}, note));
    }

    private static tokens(n: number | null): string {
        return n === null ? '—' : `${Format.int(n)} tokens`;
    }

    private static num(n: number): string {
        return Number.isInteger(n) ? Format.int(n) : n.toFixed(2);
    }

    private static flag(b: boolean): HTMLElement {
        return Dom.el('span', {class: b ? 'badge badge-active' : 'badge'}, b ? 'on' : 'off');
    }

    private static tri(b: boolean | null): DomChild {
        return b === null ? Dom.el('span', {class: 'muted'}, 'auto') : SettingsPanel.flag(b);
    }

    private static label(key: string): string {
        const s = key.replace(/_/g, ' ');
        return s.charAt(0).toUpperCase() + s.slice(1);
    }

}

