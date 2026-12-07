import {Dialog} from '../../Ui/Dialog.js';
import {Dom, type DomChild} from '../../Ui/Dom.js';
import type {CreateKeyRequest, KeyRole} from '../../Types/KeyTypes.js';

/** Form for a new API key. Resolves with the request body, or null on cancel. */
export class CreateKeyDialog extends Dialog<CreateKeyRequest> {

    protected readonly title = 'Create API key';

    protected content(): DomChild[] {
        const name = Dom.el('input', {type: 'text', required: true, placeholder: 'e.g. pegenaut-prod'});
        const tenant = Dom.el('input', {type: 'text', placeholder: 'defaults to the name'});
        const role = Dom.el('select', {},
            Dom.el('option', {value: 'user', selected: true}, 'user'),
            Dom.el('option', {value: 'admin'}, 'admin'));
        const expires = Dom.el('input', {type: 'date'});
        const form = Dom.el('form', {class: 'modal-form'},
            Dom.el('label', {}, Dom.el('span', {}, 'Name'), name),
            Dom.el('label', {}, Dom.el('span', {}, 'Tenant'), tenant),
            Dom.el('label', {}, Dom.el('span', {}, 'Role'), role),
            Dom.el('label', {}, Dom.el('span', {}, 'Expires (optional)'), expires),
            Dom.el('div', {class: 'modal-actions'},
                Dom.button('Cancel', 'secondary', () => this.close(null)),
                Dom.el('button', {type: 'submit', class: 'primary'}, 'Create')));

        form.addEventListener('submit', (ev) => {
            ev.preventDefault();

            const req: CreateKeyRequest = {name: name.value.trim(), role: role.value as KeyRole};

            if (tenant.value.trim() !== '') {
                req.tenant_id = tenant.value.trim();
            }

            if (expires.value !== '') {
                req.expires_at = new Date(`${expires.value}T23:59:59`).toISOString();
            }

            this.close(req);
        });

        return [form];
    }

}
