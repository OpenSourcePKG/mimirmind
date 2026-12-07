import {TimeSeriesChart} from 'jsngraph/chart';
import type {TimeSeries} from 'jsngraph/chart';
import {ColorScheme} from './ColorScheme.js';
import {Dom} from './Dom.js';

/** One line of a TimeChartCard: a label and how to read its value from a sample. */
export interface TimeLine<S> {
    name: string;
    pick: (sample: S) => number | undefined;
    color?: string;
}

/**
 * A titled jsNGraph TimeSeriesChart (8.34.12) that keeps its instance across
 * polls (zoom / hover survive a refresh) and takes samples with ISO times.
 */
export class TimeChartCard<S extends {t: string}> {

    public readonly element: HTMLElement;
    private readonly chart: TimeSeriesChart;

    public constructor(title: string, private readonly lines: TimeLine<S>[], format: (v: number) => string) {
        const plot = Dom.el('div', {class: 'ts-plot'});

        this.element = Dom.el('figure', {class: 'ts-card'}, plot);
        this.chart = new TimeSeriesChart(plot, {
            title, format, theme: ColorScheme.current(), navigator: false, zoom: true
        });
        ColorScheme.watch((scheme) => this.chart.setTheme(scheme));
    }

    public update(samples: S[]): void {
        const series: TimeSeries[] = [];

        for (const line of this.lines) {
            const t: number[] = [];
            const values: number[] = [];

            for (const s of samples) {
                const v = line.pick(s);

                if (v !== undefined) {
                    t.push(Date.parse(s.t));
                    values.push(v);
                }
            }

            if (values.length > 0) {
                series.push({name: line.name, t, values, fill: this.lines.length === 1, ...(line.color ? {color: line.color} : {})});
            }
        }

        this.chart.setSeries(series, null);
    }

}
