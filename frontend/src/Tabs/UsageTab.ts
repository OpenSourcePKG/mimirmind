import {ApiError} from '../Api/ApiError.js';
import type {KeyService} from '../Api/KeyService.js';
import type {SystemService} from '../Api/SystemService.js';
import type {ApiKeyEntry} from '../Types/KeyTypes.js';
import {Dom} from '../Ui/Dom.js';
import {Format} from '../Ui/Format.js';
import {JsonTree} from '../Ui/JsonTree.js';
import {Sparkline} from '../Ui/Sparkline.js';
import {Tab} from '../Ui/Tab.js';

/**
 * Token counts per key (8.34.4) with an hourly chart for the selected key.
 * Engines without the per-key routes fall back to the existing per-tenant
 * totals from `/v1/admin/tenants`.
 */
export class UsageTab extends Tab {

    public readonly id = 'usage';
    public readonly title = 'Token Usage';

    private readonly keySelect: HTMLSelectElement = Dom.el('select', {});
    private readonly chart: HTMLElement = Dom.el('div', {class: 'spark-grid'});

    public constructor(private readonly keys: KeyService, private readonly system: SystemService) {
        super();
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
        this.body.replaceChildren(
            Dom.table(['Key', 'Tenant', 'Requests', 'Prompt tokens', 'Completion tokens', 'Errors'],
                list.map((k) => [
                    k.name, k.tenant_id,
                    Format.int(k.usage?.requests), Format.int(k.usage?.prompt_tokens),
                    Format.int(k.usage?.completion_tokens), Format.int(k.usage?.errors)
                ])),
            Dom.el('div', {class: 'usage-chart-header'}, Dom.el('label', {}, Dom.el('span', {}, 'Hourly for key'), this.keySelect)),
            this.chart);
        await this.loadChart();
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

        if (id === '') {
            this.chart.replaceChildren();

            return;
        }

        const usage = await this.keys.usage(id);
        const prompt = usage.buckets.map((b) => b.prompt_tokens);
        const completion = usage.buckets.map((b) => b.completion_tokens);
        const requests = usage.buckets.map((b) => b.requests);

        this.chart.replaceChildren(
            new Sparkline('Prompt tokens / h', Format.int).render(prompt),
            new Sparkline('Completion tokens / h', Format.int).render(completion),
            new Sparkline('Requests / h', Format.int).render(requests));
    }

    private async loadTenantFallback(): Promise<void> {
        const tenants = await this.system.tenants();

        this.body.replaceChildren(
            Dom.el('p', {class: 'muted'}, 'Per-key usage is not available on this engine build — showing per-tenant totals.'),
            JsonTree.render(tenants));
    }

}
