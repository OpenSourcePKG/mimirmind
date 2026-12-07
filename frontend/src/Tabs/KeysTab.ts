import type {KeyService} from '../Api/KeyService.js';
import type {ApiKeyEntry} from '../Types/KeyTypes.js';
import {ConfirmDialog} from '../Ui/ConfirmDialog.js';
import {Dom} from '../Ui/Dom.js';
import {Format} from '../Ui/Format.js';
import {Tab} from '../Ui/Tab.js';
import {CreateKeyDialog} from './Keys/CreateKeyDialog.js';
import {RevokeKeyDialog} from './Keys/RevokeKeyDialog.js';
import {SecretDialog} from './Keys/SecretDialog.js';

/** API key list: create, block/unblock, delete (roadmap 8.34.3). */
export class KeysTab extends Tab {

    public readonly id = 'keys';
    public readonly title = 'API Keys';

    public constructor(private readonly keys: KeyService) {
        super();
    }

    protected override headerActions(): HTMLElement[] {
        return [Dom.button('New key', 'primary', () => void this.create())];
    }

    protected async load(): Promise<void> {
        const list = await this.keys.list();

        this.body.replaceChildren(list.length === 0
            ? Dom.el('p', {class: 'muted'}, 'No keys.')
            : Dom.table(
                ['Name', 'Key', 'Tenant', 'Role', 'Status', 'Running', 'Tokens (in / out)', 'Requests', 'Last used', 'Created', ''],
                list.map((k) => this.row(k))));
    }

    private row(k: ApiKeyEntry): Node[] {
        const status = Dom.el('span', {class: `badge badge-${k.status}`}, k.status);
        const usage = k.usage;

        return [
            Dom.el('span', {}, k.name, k.pinned ? Dom.el('span', {class: 'badge', title: 'from config, read-only'}, 'config') : null),
            Dom.el('code', {}, k.display_prefix),
            document.createTextNode(k.tenant_id),
            document.createTextNode(k.role),
            status,
            document.createTextNode(Format.int(k.inflight_requests ?? 0)),
            document.createTextNode(usage ? `${Format.int(usage.prompt_tokens)} / ${Format.int(usage.completion_tokens)}` : '–'),
            document.createTextNode(Format.int(usage?.requests)),
            document.createTextNode(Format.time(k.last_used_at)),
            document.createTextNode(Format.time(k.created_at)),
            this.actions(k)
        ];
    }

    private actions(k: ApiKeyEntry): HTMLElement {
        const box = Dom.el('div', {class: 'row-actions'});

        if (k.pinned) {
            return box;
        }

        if (k.status === 'active') {
            box.append(Dom.button('Block', 'danger', () => void this.revoke(k)));
        } else {
            box.append(
                Dom.button('Unblock', 'secondary', () => void this.run(() => this.keys.unrevoke(k.id))),
                Dom.button('Delete', 'danger', () => void this.remove(k)));
        }

        return box;
    }

    private async create(): Promise<void> {
        const req = await new CreateKeyDialog().open();

        if (req === null) {
            return;
        }

        await this.run(async () => {
            const res = await this.keys.create(req);

            await new SecretDialog(res.key.name, res.secret).open();
        });
    }

    private async revoke(k: ApiKeyEntry): Promise<void> {
        const choice = await new RevokeKeyDialog(k.name).open();

        if (choice !== null) {
            await this.run(() => this.keys.revoke(k.id, choice.abort_in_flight));
        }
    }

    private async remove(k: ApiKeyEntry): Promise<void> {
        const ok = await new ConfirmDialog('Delete API key', `Delete key "${k.name}" permanently?`, 'Delete').open();

        if (ok !== null) {
            await this.run(() => this.keys.remove(k.id));
        }
    }

    /** Run a mutation, then reload the list; errors go to the tab's error box. */
    private async run(action: () => Promise<unknown>): Promise<void> {
        try {
            await action();
        } catch (err) {
            this.showError(err);

            return;
        }

        await this.refresh();
    }

}
