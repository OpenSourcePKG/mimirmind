import {Dialog} from '../../Ui/Dialog.js';
import {Dom, type DomChild} from '../../Ui/Dom.js';

export interface RevokeChoice {
    abort_in_flight: boolean;
}

/**
 * Confirms blocking a key. The admin decides per action whether the key's
 * running requests are stopped too (decision 8.34.1); otherwise the block
 * only applies from the next request on.
 */
export class RevokeKeyDialog extends Dialog<RevokeChoice> {

    protected readonly title = 'Block API key';

    public constructor(private readonly keyName: string) {
        super();
    }

    protected content(): DomChild[] {
        const abort = Dom.el('input', {type: 'checkbox'});

        return [
            Dom.el('p', {}, `Block key "${this.keyName}"? New requests with this key are rejected immediately.`),
            Dom.el('label', {class: 'checkbox'}, abort, Dom.el('span', {}, 'Also stop requests that are running right now')),
            Dom.el('div', {class: 'modal-actions'},
                Dom.button('Cancel', 'secondary', () => this.close(null)),
                Dom.button('Block', 'danger', () => this.close({abort_in_flight: abort.checked})))
        ];
    }

}
