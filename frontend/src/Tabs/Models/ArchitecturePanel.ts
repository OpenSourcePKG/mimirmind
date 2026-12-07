import {ModelView} from 'jsngraph/modelview';
import type {ModelService} from '../../Api/ModelService.js';
import {ColorScheme} from '../../Ui/ColorScheme.js';
import {Dom} from '../../Ui/Dom.js';
import {ArchitectureGraph} from './ArchitectureGraph.js';

/** ModelView of one model below the models table, with level switching (8.34.12). */
export class ArchitecturePanel {

    public readonly element: HTMLElement = Dom.el('section', {class: 'arch-panel', hidden: true});
    private readonly heading: HTMLElement = Dom.el('h3', {});
    private readonly levels: HTMLElement = Dom.el('div', {class: 'arch-levels'});
    private readonly canvas: HTMLElement = Dom.el('div', {class: 'arch-canvas'});
    private readonly error: HTMLElement = Dom.el('p', {class: 'error', hidden: true});
    private view: ModelView | null = null;
    private shownId: string | null = null;

    public constructor(private readonly models: ModelService) {
        this.element.append(
            Dom.el('div', {class: 'arch-header'}, this.heading, this.levels,
                Dom.button('Fit', 'secondary', () => this.view?.fit()),
                Dom.button('Close', 'secondary', () => this.close())),
            this.error, this.canvas);
        ColorScheme.watch((scheme) => this.view?.setTheme(scheme));
    }

    public get currentId(): string | null {
        return this.shownId;
    }

    public async open(id: string, title: string): Promise<void> {
        this.element.hidden = false;
        this.heading.textContent = `Architecture · ${title}`;
        this.error.hidden = true;

        try {
            const arch = await this.models.architecture(id);

            if (this.view === null) {
                this.view = new ModelView(this.canvas, {theme: ColorScheme.current(), level: 1});
            }

            this.view.setData(ArchitectureGraph.build(arch));
            this.view.setLevel(1);
            this.renderLevels();
            this.view.fit();
            this.shownId = id;
            this.element.scrollIntoView({behavior: 'smooth', block: 'nearest'});
        } catch (err) {
            this.error.textContent = err instanceof Error ? err.message : String(err);
            this.error.hidden = false;
        }
    }

    public close(): void {
        this.element.hidden = true;
        this.shownId = null;
    }

    private renderLevels(): void {
        const view = this.view;

        if (view === null) {
            return;
        }

        const names = ['Blocks', 'Layers', 'Parts'];
        const buttons: HTMLButtonElement[] = [];

        for (let level = 0; level <= view.getMaxLevel(); level++) {
            const btn = Dom.button(names[level] ?? `Level ${level}`, level === view.getLevel() ? 'primary' : 'secondary', () => {
                view.setLevel(level);
                view.fit();
                buttons.forEach((b, i) => b.className = i === level ? 'primary' : 'secondary');
            });

            buttons.push(btn);
        }

        this.levels.replaceChildren(...buttons);
    }

}
