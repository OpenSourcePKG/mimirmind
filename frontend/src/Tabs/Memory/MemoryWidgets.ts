import {Dom} from '../../Ui/Dom.js';
import type {DomChild} from '../../Ui/Dom.js';
import {Format} from '../../Ui/Format.js';

export interface Segment {
    label: string;
    bytes: number;
    /** CSS class giving the segment colour (`seg-*`). */
    cls: string;
}

/** Small building blocks of the Memory tab: tiles, meters, stacked bars, bar lists. */
export class MemoryWidgets {

    public static card(title: string, ...children: DomChild[]): HTMLElement {
        return Dom.el('section', {class: 'mem-card'}, Dom.el('h3', {}, title), ...children);
    }

    public static tile(label: string, value: string, sub?: string, tone = ''): HTMLElement {
        return Dom.el('div', {class: `mem-tile${tone === '' ? '' : ` tone-${tone}`}`},
            Dom.el('span', {class: 'mem-tile-label'}, label),
            Dom.el('span', {class: 'mem-tile-value'}, value),
            sub === undefined ? null : Dom.el('span', {class: 'mem-tile-sub'}, sub));
    }

    /** One horizontal meter: `used` of `total`, coloured by fill level. */
    public static meter(label: string, used: number, total: number, detail?: string): HTMLElement {
        const pct = total > 0 ? Math.min(100, (used / total) * 100) : 0;
        const tone = pct >= 90 ? 'danger' : pct >= 75 ? 'warn' : 'ok';
        const fill = Dom.el('span', {class: `mem-meter-fill tone-${tone}`});

        fill.style.width = `${pct.toFixed(1)}%`;

        return Dom.el('div', {class: 'mem-meter'},
            Dom.el('div', {class: 'mem-meter-head'},
                Dom.el('span', {}, label),
                Dom.el('span', {class: 'mem-meter-value'}, `${Format.bytes(used)} / ${Format.bytes(total)} · ${pct.toFixed(0)} %`)),
            Dom.el('div', {class: 'mem-meter-track'}, fill),
            detail === undefined ? null : Dom.el('span', {class: 'mem-meter-detail muted'}, detail));
    }

    /** Stacked bar of segments over `total`, with a legend. */
    public static stack(segments: Segment[], total: number): HTMLElement {
        const bar = Dom.el('div', {class: 'mem-stack', role: 'img'});
        const legend = Dom.el('ul', {class: 'mem-legend'});

        bar.setAttribute('aria-label', segments.map((s) => `${s.label} ${Format.bytes(s.bytes)}`).join(', '));

        for (const s of segments) {
            if (s.bytes <= 0) {
                continue;
            }

            const seg = Dom.el('span', {class: `mem-seg ${s.cls}`, title: `${s.label}: ${Format.bytes(s.bytes)}`});

            seg.style.width = `${total > 0 ? Math.max(0.4, (s.bytes / total) * 100) : 0}%`;
            bar.append(seg);
            legend.append(Dom.el('li', {},
                Dom.el('span', {class: `mem-dot ${s.cls}`}),
                Dom.el('span', {class: 'mem-legend-label'}, s.label),
                Dom.el('span', {class: 'mem-legend-value'}, Format.bytes(s.bytes)),
                Dom.el('span', {class: 'muted mem-legend-pct'}, total > 0 ? `${((s.bytes / total) * 100).toFixed(1)} %` : '')));
        }

        return Dom.el('div', {}, bar, legend);
    }

    /** Rows of label + bar (relative to the largest value) + value, optional peak tick. */
    public static bars(rows: {label: DomChild; value: number; peak?: number; cls?: string; text?: string}[]): HTMLElement {
        const max = Math.max(1, ...rows.map((r) => Math.max(r.value, r.peak ?? 0)));
        const list = Dom.el('div', {class: 'mem-bars'});

        for (const r of rows) {
            const fill = Dom.el('span', {class: `mem-bar-fill ${r.cls ?? 'seg-accent'}`});
            const track = Dom.el('span', {class: 'mem-bar-track'}, fill);

            fill.style.width = `${(r.value / max) * 100}%`;

            if (r.peak !== undefined && r.peak > r.value) {
                const tick = Dom.el('span', {class: 'mem-bar-peak', title: `Peak ${Format.bytes(r.peak)}`});

                tick.style.left = `${(r.peak / max) * 100}%`;
                track.append(tick);
            }

            list.append(Dom.el('div', {class: 'mem-bar-row'},
                Dom.el('span', {class: 'mem-bar-label'}, r.label),
                track,
                Dom.el('span', {class: 'mem-bar-value'}, r.text ?? Format.bytes(r.value))));
        }

        return list;
    }

    public static note(text: string): HTMLElement {
        return Dom.el('p', {class: 'mem-note'}, text);
    }

}
