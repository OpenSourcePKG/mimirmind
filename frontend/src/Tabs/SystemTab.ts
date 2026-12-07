import {ApiError} from '../Api/ApiError.js';
import type {SystemService} from '../Api/SystemService.js';
import type {SystemSample} from '../Types/SystemTypes.js';
import {Dom} from '../Ui/Dom.js';
import {Format} from '../Ui/Format.js';
import {JsonTree} from '../Ui/JsonTree.js';
import {Tab} from '../Ui/Tab.js';
import {TimeChartCard} from '../Ui/TimeChartCard.js';

/**
 * System load: jsNGraph time-series charts (8.34.12) of the sampler's history
 * (8.34.7) — zoomable, hover shows every line at one moment — plus the raw
 * `/v1/system/status` block, which every engine build already provides.
 */
export class SystemTab extends Tab {

    public readonly id = 'system';
    public readonly title = 'System Load';
    protected override readonly pollMs = 5000;

    private static readonly windowSeconds = 3600;

    private readonly charts: HTMLElement = Dom.el('div', {class: 'ts-grid'});
    private readonly cards: TimeChartCard<SystemSample>[] = [
        new TimeChartCard<SystemSample>('Load %', [
            {name: 'GPU', pick: (s) => s.gpu_util_pct},
            {name: 'CPU', pick: (s) => s.cpu_load_pct}], Format.percent),
        new TimeChartCard<SystemSample>('Throughput tok/s', [
            {name: 'Decode', pick: (s) => s.decode_tok_s},
            {name: 'Prefill', pick: (s) => s.prefill_tok_s}], (v) => v.toFixed(1)),
        new TimeChartCard<SystemSample>('Memory', [
            {name: 'Host RAM', pick: (s) => s.ram_used_bytes},
            {name: 'VRAM', pick: (s) => s.vram_used_bytes}], Format.bytes),
        new TimeChartCard<SystemSample>('Busy slots', [
            {name: 'Busy', pick: (s) => s.slots_busy},
            {name: 'Capacity', pick: (s) => s.slots_total}], Format.int),
        new TimeChartCard<SystemSample>('GPU temperature °C', [
            {name: 'Temperature', pick: (s) => s.gpu_temp_c}], (v) => `${v.toFixed(0)} °C`),
        new TimeChartCard<SystemSample>('GPU power W', [
            {name: 'Power', pick: (s) => s.gpu_power_w}], (v) => `${v.toFixed(0)} W`),
        new TimeChartCard<SystemSample>('GPU clock MHz', [
            {name: 'Clock', pick: (s) => s.gpu_clock_mhz}], (v) => `${v.toFixed(0)} MHz`)
    ];
    private chartsMounted = false;
    private readonly status: HTMLElement = Dom.el('details', {class: 'raw-status'});

    public constructor(private readonly system: SystemService) {
        super();
        this.body.append(this.charts, this.status);
    }

    protected async load(): Promise<void> {
        await Promise.all([this.loadCharts(), this.loadStatus()]);
    }

    private async loadCharts(): Promise<void> {
        let samples: SystemSample[];

        try {
            samples = (await this.system.timeseries(SystemTab.windowSeconds)).samples;
        } catch (err) {
            if (err instanceof ApiError && err.notAvailable) {
                this.chartsMounted = false;
                this.charts.replaceChildren(Dom.el('p', {class: 'muted'},
                    'Load history is not available on this engine build (roadmap 8.34.7) — raw status below.'));

                return;
            }

            throw err;
        }

        if (!this.chartsMounted) {
            this.charts.replaceChildren(...this.cards.map((c) => c.element));
            this.chartsMounted = true;
        }

        this.cards.forEach((c) => c.update(samples));
    }

    private async loadStatus(): Promise<void> {
        const status = await this.system.status();
        const wasOpen = (this.status as HTMLDetailsElement).open;

        this.status.replaceChildren(Dom.el('summary', {}, 'Raw /v1/system/status'), JsonTree.render(status));
        (this.status as HTMLDetailsElement).open = wasOpen;
    }

}
