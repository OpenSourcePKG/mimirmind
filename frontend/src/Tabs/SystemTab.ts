import {ApiError} from '../Api/ApiError.js';
import type {SystemService} from '../Api/SystemService.js';
import type {SystemSample} from '../Types/SystemTypes.js';
import {Dom} from '../Ui/Dom.js';
import {Format} from '../Ui/Format.js';
import {JsonTree} from '../Ui/JsonTree.js';
import {Sparkline} from '../Ui/Sparkline.js';
import {Tab} from '../Ui/Tab.js';

/**
 * System load: time-series charts from the sampler (8.34.7) plus the raw
 * `/v1/system/status` block, which every engine build already provides.
 */
export class SystemTab extends Tab {

    public readonly id = 'system';
    public readonly title = 'System Load';
    protected override readonly pollMs = 5000;

    private static readonly windowSeconds = 3600;

    private readonly charts: HTMLElement = Dom.el('div', {class: 'spark-grid'});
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
                this.charts.replaceChildren(Dom.el('p', {class: 'muted'},
                    'Load history is not available on this engine build (roadmap 8.34.7) — raw status below.'));

                return;
            }

            throw err;
        }

        const series = (pick: (s: SystemSample) => number | undefined): number[] =>
            samples.map(pick).filter((v): v is number => v !== undefined);

        this.charts.replaceChildren(
            new Sparkline('GPU utilization', Format.percent, 100).render(series((s) => s.gpuUtilPct)),
            new Sparkline('GPU temperature', (v) => `${v.toFixed(0)} °C`).render(series((s) => s.gpuTempC)),
            new Sparkline('GPU power', (v) => `${v.toFixed(0)} W`).render(series((s) => s.gpuPowerW)),
            new Sparkline('CPU load', Format.percent, 100).render(series((s) => s.cpuLoadPct)),
            new Sparkline('Host RAM used', Format.bytes).render(series((s) => s.ramUsedBytes)),
            new Sparkline('VRAM used', Format.bytes).render(series((s) => s.vramUsedBytes)),
            new Sparkline('Busy slots', Format.int).render(series((s) => s.slotsBusy)),
            new Sparkline('Queue depth', Format.int).render(series((s) => s.queueDepth)),
            new Sparkline('Decode tok/s', (v) => v.toFixed(1)).render(series((s) => s.decodeTokS)),
            new Sparkline('Prefill tok/s', (v) => v.toFixed(0)).render(series((s) => s.prefillTokS)));
    }

    private async loadStatus(): Promise<void> {
        const status = await this.system.status();
        const wasOpen = (this.status as HTMLDetailsElement).open;

        this.status.replaceChildren(Dom.el('summary', {}, 'Raw /v1/system/status'), JsonTree.render(status));
        (this.status as HTMLDetailsElement).open = wasOpen;
    }

}
