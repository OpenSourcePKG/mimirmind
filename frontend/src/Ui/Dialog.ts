import {Dom, type DomChild} from './Dom.js';

/**
 * Modal built on the native `<dialog>` element. Subclasses fill `content`
 * and resolve the promise returned by `open()` via `close(value)`.
 */
export abstract class Dialog<T> {

    private readonly dialog: HTMLDialogElement = Dom.el('dialog', {class: 'modal'});
    private resolver: ((value: T | null) => void) | null = null;

    protected abstract readonly title: string;

    public open(): Promise<T | null> {
        const closeBtn = Dom.button('×', 'link-btn', () => this.close(null));

        closeBtn.setAttribute('aria-label', 'Close');
        this.dialog.replaceChildren(Dom.el('div', {class: 'modal-header'}, Dom.el('h3', {}, this.title), closeBtn));
        Dom.append(this.dialog, this.content());
        this.dialog.addEventListener('cancel', (ev) => {
            ev.preventDefault();
            this.close(null);
        });
        document.body.append(this.dialog);
        this.dialog.showModal();

        return new Promise<T | null>((resolve) => {
            this.resolver = resolve;
        });
    }

    protected close(value: T | null): void {
        this.dialog.close();
        this.dialog.remove();
        this.resolver?.(value);
        this.resolver = null;
    }

    protected abstract content(): DomChild[];

}
