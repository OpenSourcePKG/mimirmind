export type DomChild = Node | string | null | undefined | false;
export type DomAttrs = Record<string, string | boolean | undefined>;

/**
 * DOM helpers. Text always goes in as text nodes — never innerHTML — so
 * engine-provided strings (key names, model ids) cannot inject markup.
 */
export class Dom {

    public static byId<T extends HTMLElement = HTMLElement>(id: string): T {
        const el = document.getElementById(id);

        if (el === null) {
            throw new Error(`missing element #${id}`);
        }

        return el as T;
    }

    public static el<K extends keyof HTMLElementTagNameMap>(
        tag: K,
        attrs: DomAttrs = {},
        ...children: DomChild[]
    ): HTMLElementTagNameMap[K] {
        const node = document.createElement(tag);

        for (const [name, value] of Object.entries(attrs)) {
            if (value === undefined || value === false) {
                continue;
            }

            node.setAttribute(name, value === true ? '' : value);
        }

        Dom.append(node, children);

        return node;
    }

    public static append(parent: Node & ParentNode, children: DomChild[]): void {
        for (const child of children) {
            if (child !== null && child !== undefined && child !== false) {
                parent.append(child);
            }
        }
    }

    public static button(label: string, cls: string, onClick: () => void, disabled = false): HTMLButtonElement {
        const btn = Dom.el('button', {type: 'button', class: cls, disabled}, label);

        btn.addEventListener('click', onClick);

        return btn;
    }

    /** Simple table: header labels + rows of cells. */
    public static table(headers: string[], rows: DomChild[][]): HTMLTableElement {
        const thead = Dom.el('thead', {}, Dom.el('tr', {}, ...headers.map((t) => Dom.el('th', {}, t))));
        const tbody = Dom.el('tbody');

        for (const row of rows) {
            tbody.append(Dom.el('tr', {}, ...row.map((c) => Dom.el('td', {}, c))));
        }

        return Dom.el('table', {class: 'data-table'}, thead, tbody);
    }

}
