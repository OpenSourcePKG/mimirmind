import {Dom} from './Dom.js';

/** Small titled inline-SVG line chart, no chart library. */
export class Sparkline {

    private static readonly svgNs = 'http://www.w3.org/2000/svg';
    private static readonly width = 320;
    private static readonly height = 64;

    public constructor(
        private readonly label: string,
        private readonly format: (v: number) => string,
        private readonly max?: number
    ) {}

    public render(values: number[]): HTMLElement {
        const last = values.length > 0 ? values[values.length - 1] : undefined;

        return Dom.el('figure', {class: 'spark-card'},
            Dom.el('figcaption', {},
                Dom.el('span', {class: 'spark-label'}, this.label),
                Dom.el('span', {class: 'spark-value'}, last === undefined ? '–' : this.format(last))),
            this.svg(values));
    }

    private svg(values: number[]): SVGSVGElement {
        const w = Sparkline.width;
        const h = Sparkline.height;
        const svg = document.createElementNS(Sparkline.svgNs, 'svg');

        svg.setAttribute('viewBox', `0 0 ${w} ${h}`);
        svg.setAttribute('class', 'sparkline');
        svg.setAttribute('role', 'img');
        svg.setAttribute('aria-label', this.label);

        if (values.length < 2) {
            return svg;
        }

        const max = this.max ?? Math.max(...values, 1);
        const step = w / (values.length - 1);
        const points = values.map((v, i) =>
            `${(i * step).toFixed(1)},${(h - 2 - (Math.min(v, max) / max) * (h - 4)).toFixed(1)}`);
        const line = document.createElementNS(Sparkline.svgNs, 'polyline');

        line.setAttribute('points', points.join(' '));
        line.setAttribute('fill', 'none');
        line.setAttribute('class', 'sparkline-line');
        svg.append(line);

        return svg;
    }

}
