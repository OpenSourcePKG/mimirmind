import {Dom} from './Dom.js';
import {Icons} from './Icons.js';
import type {Tab} from './Tab.js';

/** Side navigation (a scrollable bar on narrow screens) + panels. Remembers the last tab in the URL hash. */
export class TabHost {

    private readonly bar: HTMLElement = Dom.el('nav', {class: 'tabs', role: 'tablist', 'aria-label': 'Sections'});
    private readonly panels: HTMLElement = Dom.el('div', {class: 'tab-panels'});
    private readonly buttons = new Map<string, HTMLButtonElement>();
    private active: Tab | null = null;

    public constructor(private readonly tabs: Tab[]) {}

    public mount(root: HTMLElement): void {
        for (const tab of this.tabs) {
            const btn = Dom.el('button', {
                type: 'button',
                class: 'tab-btn',
                role: 'tab',
                'aria-controls': `tab-panel-${tab.id}`,
                'aria-selected': 'false',
                title: tab.title
            }, Icons.get(tab.id), Dom.el('span', {class: 'tab-label'}, tab.title));

            btn.addEventListener('click', () => this.select(tab.id));
            this.buttons.set(tab.id, btn);
            this.bar.append(btn);
            this.panels.append(tab.mount());
        }

        root.replaceChildren(Dom.el('div', {class: 'shell'}, this.bar, this.panels));
    }

    /** Show the tab from the URL hash, or the first one. */
    public start(): void {
        const fromHash = window.location.hash.replace(/^#/u, '');
        const initial = this.tabs.find((t) => t.id === fromHash) ?? this.tabs[0];

        if (initial !== undefined) {
            this.select(initial.id);
        }
    }

    public stop(): void {
        this.active?.hide();
        this.active = null;
    }

    public select(id: string): void {
        const next = this.tabs.find((t) => t.id === id);

        if (next === undefined || next === this.active) {
            return;
        }

        this.active?.hide();
        this.active = next;

        for (const [tabId, btn] of this.buttons) {
            const selected = tabId === id;

            btn.classList.toggle('active', selected);
            btn.setAttribute('aria-selected', String(selected));
        }

        history.replaceState(null, '', `#${id}`);
        next.show();
    }

}
