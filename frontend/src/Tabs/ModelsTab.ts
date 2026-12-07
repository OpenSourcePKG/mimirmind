import type {ModelService} from '../Api/ModelService.js';
import type {ModelEntry} from '../Types/ModelTypes.js';
import {Dom} from '../Ui/Dom.js';
import {Format} from '../Ui/Format.js';
import {Tab} from '../Ui/Tab.js';
import {ArchitecturePanel} from './Models/ArchitecturePanel.js';
import {SettingsPanel} from './Models/SettingsPanel.js';

/**
 * Which models the engine serves and which are loaded right now (8.34.10):
 * task, default flag, context size, weights + KV memory, running requests.
 * Loaded chat models open their architecture as a jsNGraph ModelView (8.34.12)
 * and their effective settings (8.34.14).
 */
export class ModelsTab extends Tab {

    public readonly id = 'models';
    public readonly title = 'Models';
    protected override readonly pollMs = 5000;

    private readonly list: HTMLElement = Dom.el('div', {});
    private readonly arch: ArchitecturePanel;
    private readonly settings: SettingsPanel;

    public constructor(private readonly models: ModelService) {
        super();
        this.arch = new ArchitecturePanel(models);
        this.settings = new SettingsPanel(models);
        this.body.append(this.list, this.settings.element, this.arch.element);
    }

    protected async load(): Promise<void> {
        const res = await this.models.list();

        const summary = Dom.el('p', {class: 'muted'},
            `${res.loaded_count} of ${res.models.length} loaded · weights ${Format.bytes(res.weights_bytes)}`
            + ` · default ${res.default_model ?? '—'}`
            + `${res.pool_mode ? ' · pool mode (chat models load on demand)' : ''}`
            + ` · engine up since ${Format.time(res.started_at)} (${Format.duration(res.started_at)})`);

        this.list.replaceChildren(summary, res.models.length === 0
            ? Dom.el('p', {class: 'muted'}, 'No models configured.')
            : Dom.table(['Model', 'Task', 'State', 'Context', 'Weights', 'KV cache', 'Running', 'Requests since start', ''],
                res.models.map((m) => [
                    ModelsTab.modelLabel(m), m.task, ModelsTab.state(m),
                    m.context_tokens === null ? '—' : Format.int(m.context_tokens),
                    m.weights_bytes === null ? '—' : Format.bytes(m.weights_bytes),
                    m.kv_resident_bytes === null ? '—' : Format.bytes(m.kv_resident_bytes),
                    m.task === 'chat' ? Format.int(m.running_requests) : '—',
                    m.task === 'chat' ? Format.int(m.requests_since_boot) : '—',
                    m.task === 'chat' && m.loaded
                        ? Dom.el('span', {class: 'row-actions'},
                            Dom.button(this.settings.currentId === m.id ? 'Shown' : 'Settings', 'secondary',
                                () => void this.settings.open(m.id, m.title)),
                            Dom.button(this.arch.currentId === m.id ? 'Shown' : 'Architecture', 'secondary',
                                () => void this.arch.open(m.id, m.title)))
                        : ''
                ])));
    }

    private static modelLabel(m: ModelEntry): Node {
        const cell = Dom.el('span', {}, m.title);

        if (m.title !== m.id) {
            cell.append(' ', Dom.el('span', {class: 'muted'}, m.id));
        }

        if (m.default) {
            cell.append(Dom.el('span', {class: 'badge'}, 'default'));
        }

        return cell;
    }

    private static state(m: ModelEntry): Node {
        return m.loaded
            ? Dom.el('span', {class: 'badge badge-active'}, 'loaded')
            : Dom.el('span', {class: 'badge badge-revoked'}, 'not loaded');
    }

}
