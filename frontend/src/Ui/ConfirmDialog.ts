import {Dialog} from './Dialog.js';
import {Dom, type DomChild} from './Dom.js';

/** Generic yes/no confirmation (used for deleting a key). */
export class ConfirmDialog extends Dialog<true> {

    public constructor(
        protected readonly title: string,
        private readonly message: string,
        private readonly confirmLabel: string
    ) {
        super();
    }

    protected content(): DomChild[] {
        return [
            Dom.el('p', {}, this.message),
            Dom.el('div', {class: 'modal-actions'},
                Dom.button('Cancel', 'secondary', () => this.close(null)),
                Dom.button(this.confirmLabel, 'danger', () => this.close(true)))
        ];
    }

}
