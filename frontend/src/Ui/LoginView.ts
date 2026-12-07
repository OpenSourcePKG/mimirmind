import {Dom} from './Dom.js';

/** Login card: one password field for the admin API key. */
export class LoginView {

    private readonly input: HTMLInputElement = Dom.el('input', {
        type: 'password',
        autocomplete: 'current-password',
        placeholder: 'sk-mimir-…',
        required: true
    });

    private readonly submitBtn: HTMLButtonElement = Dom.el('button', {type: 'submit', class: 'primary'}, 'Sign in');
    private readonly errorBox: HTMLElement = Dom.el('p', {class: 'error', hidden: true});
    private readonly root: HTMLElement;

    public constructor(onSubmit: (adminKey: string) => Promise<void>) {
        const form = Dom.el('form', {},
            Dom.el('label', {}, Dom.el('span', {}, 'Admin API key'), this.input),
            this.submitBtn);

        form.addEventListener('submit', (ev) => {
            ev.preventDefault();
            void this.submit(onSubmit);
        });

        this.root = Dom.el('section', {class: 'login-card'},
            Dom.el('h2', {}, 'MimirMind Admin'),
            Dom.el('p', {class: 'muted'}, 'Sign in with an API key that has the admin role.'),
            form,
            this.errorBox);
    }

    public mount(parent: HTMLElement): void {
        parent.replaceChildren(this.root);
        this.input.focus();
    }

    private async submit(onSubmit: (adminKey: string) => Promise<void>): Promise<void> {
        const key = this.input.value.trim();

        if (key === '') {
            return;
        }

        this.submitBtn.disabled = true;
        this.errorBox.hidden = true;

        try {
            await onSubmit(key);
            this.input.value = '';
        } catch (err) {
            this.errorBox.textContent = err instanceof Error ? err.message : String(err);
            this.errorBox.hidden = false;
        } finally {
            this.submitBtn.disabled = false;
        }
    }

}
