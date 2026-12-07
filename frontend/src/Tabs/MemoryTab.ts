import type {SystemService} from '../Api/SystemService.js';
import type {MemoryResponse} from '../Types/MemoryTypes.js';
import {Dom} from '../Ui/Dom.js';
import {Format} from '../Ui/Format.js';
import {JsonTree} from '../Ui/JsonTree.js';
import {Tab} from '../Ui/Tab.js';
import {MemoryWidgets as W} from './Memory/MemoryWidgets.js';
import type {Segment} from './Memory/MemoryWidgets.js';

/**
 * Memory (8.16 data, 8.34 view): device and host usage, what the engine's
 * allocator holds per category, resident models and their weights, and the
 * kernel's free-page picture. The raw response stays available below.
 */
export class MemoryTab extends Tab {

    public readonly id = 'memory';
    public readonly title = 'Memory';
    protected override readonly pollMs = 10000;

    private static readonly categoryLabels: Record<string, string> = {
        weights: 'Weights', kv_cache: 'KV cache', session: 'Sessions', scratch: 'Scratch', unknown: 'Other'
    };

    private readonly content: HTMLElement = Dom.el('div', {class: 'mem-grid'});
    private readonly raw: HTMLDetailsElement = Dom.el('details', {class: 'raw-status'});

    public constructor(private readonly system: SystemService) {
        super();
        this.body.append(this.content, this.raw);
    }

    protected async load(): Promise<void> {
        const m = (await this.system.memory()) as MemoryResponse;

        this.content.replaceChildren(
            this.overview(m),
            this.allocator(m),
            this.models(m),
            this.host(m),
            this.freePages(m));
        this.raw.replaceChildren(Dom.el('summary', {}, 'Raw response'), JsonTree.render(m));
    }

    private overview(m: MemoryResponse): HTMLElement {
        const d = m.device;
        const tiles = Dom.el('div', {class: 'mem-tiles'});

        if (d?.available === true && d.total_bytes !== undefined) {
            const used = d.used_bytes ?? d.total_bytes - (d.free_bytes ?? 0);
            const pct = (used / d.total_bytes) * 100;

            tiles.append(
                W.tile('Device used', Format.bytes(used), `${pct.toFixed(0)} % of ${Format.bytes(d.total_bytes)}`,
                    pct >= 90 ? 'danger' : pct >= 75 ? 'warn' : ''),
                W.tile('Device free', Format.bytes(d.free_bytes), 'available for new allocations', 'ok'));
        }

        const p = m.host?.process;
        const s = m.host?.system;

        if (p?.rss_bytes !== undefined) {
            tiles.append(W.tile('Engine RSS', Format.bytes(p.rss_bytes), `PSS ${Format.bytes(p.pss_bytes)}`));
        }

        if (s?.mem_available_bytes !== undefined) {
            tiles.append(W.tile('Host available', Format.bytes(s.mem_available_bytes), `of ${Format.bytes(s.mem_total_bytes)}`));
        }

        const meter = d?.available === true && d.total_bytes !== undefined
            ? W.meter('Device memory', d.used_bytes ?? 0, d.total_bytes)
            : W.note('Device memory is not reported by this backend.');

        return Dom.el('div', {class: 'mem-span'}, tiles, Dom.el('section', {class: 'mem-card'}, meter));
    }

    private allocator(m: MemoryResponse): HTMLElement {
        const cats = Object.entries(m.allocator_categories ?? {})
            .sort((a, b) => b[1].live_bytes - a[1].live_bytes);

        if (cats.length === 0) {
            return W.card('Allocator', W.note('No allocator categories on this backend.'));
        }

        const segments: Segment[] = cats.map(([k, v]) => ({
            label: MemoryTab.categoryLabels[k] ?? k, bytes: v.live_bytes, cls: `seg-${k}`
        }));
        const total = segments.reduce((a, s) => a + s.bytes, 0);
        const device = m.device?.total_bytes;
        const ext = m.external;

        return W.card('Allocator by category',
            Dom.el('p', {class: 'muted mem-sub'}, `${Format.bytes(total)} tracked live by the engine's allocator`),
            W.stack(segments, total),
            W.bars(cats.map(([k, v]) => ({
                label: MemoryTab.categoryLabels[k] ?? k,
                value: v.live_bytes,
                peak: v.peak_bytes,
                cls: `seg-${k}`,
                text: `${Format.bytes(v.live_bytes)}  ·  peak ${Format.bytes(v.peak_bytes)}`
            }))),
            device !== undefined && total > device
                ? W.note('The tracked total exceeds device memory: categories count what was allocated, and on unified memory (GB10) pages are committed only when first used. The KV cache reserves every serving slot for the full context up front; the device meter above shows what is really in use.')
                : null,
            ext?.available === true
                ? W.note(`Outside the allocator: ${Format.bytes(ext.bytes)}${ext.note === undefined ? '' : ` — ${ext.note}`}`)
                : null);
    }

    private models(m: MemoryResponse): HTMLElement {
        const ms = m.models;

        if (ms?.available !== true || ms.resident === undefined || ms.resident.length === 0) {
            return W.card('Resident models', W.note('No model information.'));
        }

        const rows = [...ms.resident].sort((a, b) => (b.weight_bytes ?? 0) - (a.weight_bytes ?? 0));
        const rec = ms.weights_reconciliation;

        return W.card('Resident models',
            Dom.el('p', {class: 'muted mem-sub'},
                `${rows.length} resident · mode ${ms.mode ?? '–'} · ${Format.bytes(rows.reduce((a, r) => a + (r.weight_bytes ?? 0), 0))} weights`),
            W.bars(rows.map((r) => ({
                label: Dom.el('span', {class: 'mem-model'},
                    Dom.el('span', {class: 'mem-model-title', title: r.id}, r.title ?? r.id),
                    Dom.el('span', {class: 'mem-model-meta'},
                        Dom.el('span', {class: 'badge'}, r.role ?? 'model'),
                        r.default === true ? Dom.el('span', {class: 'badge badge-active'}, 'default') : null)),
                value: r.weight_bytes ?? 0,
                cls: r.in_generative_pool === true ? 'seg-weights' : 'seg-session'
            }))),
            rec === undefined ? null : Dom.el('div', {class: 'mem-rec'},
                Dom.el('div', {}, Dom.el('span', {class: 'muted'}, 'Allocator weights '), Format.bytes(rec.allocator_weights_bytes)),
                Dom.el('div', {}, Dom.el('span', {class: 'muted'}, 'Attributed to models '), Format.bytes(rec.attributed_bytes)),
                Dom.el('div', {}, Dom.el('span', {class: 'muted'}, 'Extra layouts / workspaces '), Format.bytes(rec.unattributed_bytes))),
            rec?.note === undefined ? null : Dom.el('details', {class: 'mem-details'},
                Dom.el('summary', {}, 'What is unattributed?'), Dom.el('p', {}, rec.note)));
    }

    private host(m: MemoryResponse): HTMLElement {
        const h = m.host;

        if (h?.available !== true) {
            return W.card('Host', W.note('Host memory is not reported.'));
        }

        const s = h.system;
        const p = h.process;
        const total = s?.mem_total_bytes ?? 0;

        return W.card('Host memory',
            total > 0 ? W.meter('System in use', total - (s?.mem_available_bytes ?? 0), total,
                `${Format.bytes(s?.mem_free_bytes)} completely free`) : null,
            p === undefined ? null : W.bars([
                {label: 'Resident (RSS)', value: p.rss_bytes ?? 0, cls: 'seg-accent'},
                {label: 'Proportional (PSS)', value: p.pss_bytes ?? 0, cls: 'seg-kv_cache'},
                {label: 'Anonymous', value: p.anonymous_bytes ?? 0, cls: 'seg-scratch'}
            ]),
            W.note('On unified memory (GB10) host and device share one pool, so these numbers overlap with the device memory above.'));
    }

    private freePages(m: MemoryResponse): HTMLElement {
        const f = m.host?.fragmentation;
        const orders = f?.free_blocks_by_order ?? [];

        if (orders.length === 0) {
            return W.card('Free pages', W.note(m.fragmentation?.reason ?? 'No fragmentation data.'));
        }

        const largest = f?.largest_free_contiguous_bytes;

        return W.card('Free pages by block size',
            Dom.el('p', {class: 'muted mem-sub'},
                `${Format.bytes(f?.buddy_free_bytes)} free · largest contiguous block ${Format.bytes(largest)}`),
            W.bars(orders.map((o) => ({
                label: Format.bytes(o.block_bytes),
                value: o.block_bytes * o.free_blocks,
                cls: o.block_bytes >= 2 * 1024 * 1024 ? 'seg-weights' : 'seg-unknown',
                text: `${Format.bytes(o.block_bytes * o.free_blocks)} · ${Format.int(o.free_blocks)}×`
            }))),
            W.note('Kernel buddy allocator. Blocks of 2 MiB and more (blue) can back huge pages; many small free blocks mean fragmented memory.'));
    }

}
