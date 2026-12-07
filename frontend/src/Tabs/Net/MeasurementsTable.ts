import type {NetMeasurements} from 'jsngraph/netview';
import {Dom} from '../../Ui/Dom.js';

/** NetView's summary numbers of one trace as a small key/value table. */
export class MeasurementsTable {

    public static render(m: NetMeasurements | null, notes: readonly string[]): HTMLElement {
        if (m === null) {
            return Dom.el('p', {class: 'muted'}, 'Run a trace to see where the answer forms.');
        }

        const num = (v: number | null, digits = 2): string => v === null ? '—' : v.toFixed(digits);
        const block = (v: number | null): string => v === null ? 'never' : `block ${v}`;
        const table = Dom.table(['Measure', 'Value'], [
            ['Answer first in lens top-k', block(m.firstSeenBlock)],
            ['Answer settles (lens top-1)', block(m.settleBlock)],
            ['Largest residual update', block(m.peakUpdateBlock)],
            ['Lens entropy first → last', `${num(m.entropyStart)} → ${num(m.entropyEnd)}`],
            ['Residual norm growth', m.normGrowth === null ? '—' : `${num(m.normGrowth, 1)}×`],
            ['Mean attention focus', num(m.meanFocus)],
            ['Distinct experts at the token', m.distinctExperts === null ? '—' : String(m.distinctExperts)]
        ]);

        if (notes.length === 0) {
            return table;
        }

        return Dom.el('div', {}, table,
            Dom.el('ul', {class: 'muted net-notes'}, ...notes.map((n) => Dom.el('li', {}, n))));
    }

}
