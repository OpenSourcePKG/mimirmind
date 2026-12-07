import {BarChart} from 'jsngraph/chart';
import type {KeyUsageResponse} from '../../Types/KeyTypes.js';
import {ColorScheme} from '../../Ui/ColorScheme.js';
import {Dom} from '../../Ui/Dom.js';
import {Format} from '../../Ui/Format.js';

/** Prompt + completion tokens per hour of one key, stacked (jsNGraph BarChart, 8.34.12). */
export class HourlyUsageChart {

    public static readonly hours = 48;

    public readonly element: HTMLElement;
    private readonly chart: BarChart;

    public constructor() {
        const plot = Dom.el('div', {class: 'bar-plot'});

        this.element = Dom.el('figure', {class: 'ts-card'}, plot);
        this.chart = new BarChart(plot, {mode: 'stacked', theme: ColorScheme.current(), format: Format.int, legend: true});
        ColorScheme.watch((scheme) => this.chart.setTheme(scheme));
    }

    public update(usage: KeyUsageResponse): void {
        const buckets = usage.buckets.slice(-HourlyUsageChart.hours);
        const categories = buckets.map((b) => {
            const d = new Date(b.hour);

            return d.getHours() === 0 ? `${d.getDate()}.${d.getMonth() + 1}.` : `${String(d.getHours()).padStart(2, '0')}h`;
        });

        this.chart.setData([{
            title: `Tokens per hour, last ${HourlyUsageChart.hours} h`,
            series: [
                {name: 'Prompt', values: buckets.map((b) => b.prompt_tokens)},
                {name: 'Completion', values: buckets.map((b) => b.completion_tokens)}
            ]
        }], categories);
    }

}
