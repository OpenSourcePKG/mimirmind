import {Dialog} from '../../Ui/Dialog.js';
import {Dom, type DomChild} from '../../Ui/Dom.js';

/**
 * Shows a freshly created secret exactly once. The engine stores only its
 * hash, so it cannot be shown again after this dialog is closed.
 */
export class SecretDialog extends Dialog<true> {

    protected readonly title = 'New API key';

    public constructor(private readonly keyName: string, private readonly secret: string) {
        super();
    }

    protected content(): DomChild[] {
        const field = Dom.el('input', {type: 'text', readonly: true, class: 'secret-field', value: this.secret});
        const status = Dom.el('span', {class: 'muted'});
        const copy = Dom.button('Copy', 'secondary', () => {
            void navigator.clipboard.writeText(this.secret).then(
                () => { status.textContent = 'Copied.'; },
                () => { field.select(); status.textContent = 'Select and copy manually.'; }
            );
        });

        return [
            Dom.el('p', {}, `Key "${this.keyName}" was created. Copy the secret now — it will not be shown again.`),
            Dom.el('div', {class: 'secret-row'}, field, copy),
            status,
            Dom.el('div', {class: 'modal-actions'}, Dom.button('Done', 'primary', () => this.close(true)))
        ];
    }

}
