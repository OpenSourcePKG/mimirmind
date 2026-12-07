import {ApiError} from '../Api/ApiError.js';
import type {KeyService} from '../Api/KeyService.js';
import type {SystemService} from '../Api/SystemService.js';
import type {ApiKeyEntry} from '../Types/KeyTypes.js';
import {Dom} from '../Ui/Dom.js';
import {Format} from '../Ui/Format.js';
import {JsonTree} from '../Ui/JsonTree.js';
import {Tab} from '../Ui/Tab.js';
import {HourlyUsageChart} from './Usage/HourlyUsageChart.js';
import {TodayClock} from './Usage/TodayClock.js';

/**
 * Token counts per key (8.34.4), today's use of every key on a 24 h dial and
 * an hourly bar chart for the selected key (jsNGraph DayClock / BarChart, 8.34.12).
 * Engines without the per-key routes fall back to the existing per-tenant
 * totals from `/v1/admin/tenants`.
 */
export class UsageTab extends Tab {

    public readonly id = 'usage';
    public readonly title = 'Token Usage';

    private readonly keySelect: HTMLSelectElement = Dom.el('select', {});
    private readonly chart = new HourlyUsageChart();
    private readonly today: TodayClock;
    private readonly totals: HTMLElement = Dom.el('div', {});
    private mounted = false;

    public constructor(private readonly keys: KeyService, private readonly system: SystemService) {
        super();
        this.today = new TodayClock(keys);
        this.keySelect.addEventListener('change', () => void this.loadChart());
    }

    protected async load(): Promise<void> {
        let list: ApiKeyEntry[];

        try {
            list = await this.keys.list();
        } catch (err) {
            if (err instanceof ApiError && err.notAvailable) {
                await this.loadTenantFallback();

                return;
            }

            throw err;
        }

        this.fillKeySelect(list);

        if (!this.mounted) {
            this.body.replaceChildren(this.totals, this.today.element,
                Dom.el('div', {class: 'usage-chart-header'}, Dom.el('label', {}, Dom.el('span', {}, 'Hourly for key'), this.keySelect)),
                this.chart.element);
            this.mounted = true;
        }

        this.totals.replaceChildren(
            Dom.table(['Key', 'Tenant', 'Requests', 'Prompt tokens', 'Completion tokens', 'Errors'],
                list.map((k) => [
                    k.name, k.tenant_id,
                    Format.int(k.usage?.requests), Format.int(k.usage?.prompt_tokens),
                    Format.int(k.usage?.completion_tokens), Format.int(k.usage?.errors)
                ])));
        await Promise.all([this.loadChart(), this.today.update(list)]);
    }

    private fillKeySelect(list: ApiKeyEntry[]): void {
        const previous = this.keySelect.value;

        this.keySelect.replaceChildren(...list.map((k) => Dom.el('option', {value: k.id}, k.name)));

        if (list.some((k) => k.id === previous)) {
            this.keySelect.value = previous;
        }
    }

    private async loadChart(): Promise<void> {
        const id = this.keySelect.value;

        this.chart.element.hidden = id === '';

        if (id !== '') {
            this.chart.update(await this.keys.usage(id));
        }
    }

    private async loadTenantFallback(): Promise<void> {
        const tenants = await this.system.tenants();

        this.mounted = false;
        this.body.replaceChildren(
            Dom.el('p', {class: 'muted'}, 'Per-key usage is not available on this engine build — showing per-tenant totals.'),
            JsonTree.render(tenants));
    }

}
