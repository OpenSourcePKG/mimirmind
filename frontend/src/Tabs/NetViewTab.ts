import {NetHugin, NetView} from 'jsngraph/netview';
import type {HuginOutputs, NetModel} from 'jsngraph/netview';
import type {HuginService} from '../Api/HuginService.js';
import type {ModelService} from '../Api/ModelService.js';
import {ColorScheme} from '../Ui/ColorScheme.js';
import {Dom} from '../Ui/Dom.js';
import type {TraceRequest} from '../Types/HuginTypes.js';
import {Tab} from '../Ui/Tab.js';
import {AnswerStepper} from './Net/AnswerStepper.js';
import {HuginStatusLine} from './Net/HuginStatusLine.js';
import {MeasurementsTable} from './Net/MeasurementsTable.js';

/**
 * Net view (8.34.11): the default chat model drawn whole by jsNGraph's
 * NetView — one column per block, its residual stream folded into bins,
 * heads and experts below — and one prompt's run laid over it. The trace
 * comes from the Hugin daemon beside the engine (POST /v1/admin/trace), or
 * from a Hugin trace JSON dropped on the view.
 */
export class NetViewTab extends Tab {

    public readonly id = 'net';
    public readonly title = 'Net view';
    protected override readonly pollMs = 10000;

    private readonly statusBox: HTMLElement = Dom.el('div', {});
    private readonly prompt: HTMLTextAreaElement = Dom.el('textarea', {
        rows: '2', maxlength: '4000', placeholder: 'Prompt, e.g. The capital of France is', class: 'net-prompt'
    });
    private readonly position: HTMLInputElement = Dom.el('input', {
        type: 'number', placeholder: '-1', title: 'Token to trace (negative counts from the end)', class: 'net-pos'
    });
    private readonly chat: HTMLInputElement = Dom.el('input', {
        type: 'checkbox', title: 'Wrap the prompt as a user turn in the chat template: the model answers instead of continuing the text'
    });
    private readonly traceBtn: HTMLButtonElement;
    private readonly progress: HTMLElement = Dom.el('span', {class: 'muted'});
    private readonly canvas: HTMLElement = Dom.el('div', {class: 'net-canvas'});
    private readonly measures: HTMLElement = Dom.el('div', {class: 'net-measures'});
    private readonly stepper: AnswerStepper;
    private view: NetView | null = null;
    private modelShape: Partial<NetModel> = {};
    private modelShown = false;
    private running = false;

    public constructor(private readonly hugin: HuginService, private readonly models: ModelService) {
        super();
        this.prompt.value = 'The capital of France is';
        this.traceBtn = Dom.button('Trace', 'primary', () => void this.trace());
        this.stepper = new AnswerStepper({
            trace: (req) => this.hugin.trace(req),
            show: (out) => {
                this.showTrace(out);
                this.clearError();
            },
            setBusy: (busy, message) => {
                this.traceBtn.disabled = busy || this.stepper.isBusy();
                this.progress.textContent = message;

                if (!busy) {
                    void this.loadStatus().catch(() => undefined);
                }
            },
            error: (err) => this.showError(err)
        });

        const file: HTMLInputElement = Dom.el('input', {type: 'file', accept: 'application/json,.json', hidden: true});
        const load = Dom.button('Load trace JSON…', 'secondary', () => file.click());

        file.addEventListener('change', () => {
            const f = file.files?.[0];

            if (f !== undefined) {
                void this.loadFile(f);
            }

            file.value = '';
        });
        this.canvas.addEventListener('dragover', (e) => e.preventDefault());
        this.canvas.addEventListener('drop', (e) => {
            e.preventDefault();
            const f = e.dataTransfer?.files[0];

            if (f !== undefined) {
                void this.loadFile(f);
            }
        });

        const tools = Dom.el('div', {class: 'net-tools'},
            Dom.button('Fit', 'secondary', () => this.view?.fit()),
            Dom.button('+', 'secondary', () => this.view?.zoomIn()),
            Dom.button('−', 'secondary', () => this.view?.zoomOut()),
            Dom.button('Replay', 'secondary', () => this.view?.replay()));

        this.body.append(
            this.statusBox,
            Dom.el('div', {class: 'net-form'}, this.prompt,
                Dom.el('label', {}, Dom.el('span', {}, 'Token'), this.position),
                Dom.el('label', {class: 'net-chat'}, this.chat, Dom.el('span', {}, 'As chat')),
                this.traceBtn, load, file, this.progress),
            this.stepper.element, tools, this.canvas, this.measures);
        this.measures.replaceChildren(MeasurementsTable.render(null, []));
        ColorScheme.watch((scheme) => this.view?.setTheme(scheme));
    }

    protected async load(): Promise<void> {
        this.ensureView();
        await Promise.all([this.loadStatus(), this.modelShown ? Promise.resolve() : this.loadShape()]);
    }

    private ensureView(): NetView {
        if (this.view === null) {
            this.view = new NetView(this.canvas, {theme: ColorScheme.current(), bins: 48, pathWidth: 6});
        }

        return this.view;
    }

    private async loadStatus(): Promise<void> {
        this.statusBox.replaceChildren(HuginStatusLine.render(await this.hugin.status()));
    }

    /** Before any trace: the default chat model's shape from the engine. */
    private async loadShape(): Promise<void> {
        const list = await this.models.list();

        if (list.default_model === null) {
            return;
        }

        const arch = await this.models.architecture(list.default_model);

        this.modelShape = NetHugin.model({model: {...arch, name: arch.id}});
        this.ensureView().setModel(this.modelShape as NetModel);
        this.modelShown = true;
    }

    private async trace(): Promise<void> {
        const text = this.prompt.value.trim();

        if (text === '' || this.running || this.stepper.isBusy()) {
            return;
        }

        const pos = this.position.value.trim();
        const started = performance.now();
        const tick = window.setInterval(() => {
            this.progress.textContent = `Tracing… ${((performance.now() - started) / 1000).toFixed(0)} s`
                + ' (after idle Hugin first attaches to the weights)';
        }, 500);

        this.running = true;
        this.traceBtn.disabled = true;
        this.progress.textContent = 'Tracing…';

        try {
            const req: TraceRequest = {text, chat: this.chat.checked};

            if (pos !== '') {
                req.position = Number(pos);
            }

            const out = await this.hugin.trace(req);

            this.showTrace(out);
            this.stepper.start(out);
            this.clearError();
            this.progress.textContent = `Traced in ${((performance.now() - started) / 1000).toFixed(1)} s`;
        } catch (err) {
            this.progress.textContent = '';
            this.showError(err);
        } finally {
            window.clearInterval(tick);
            this.running = false;
            this.traceBtn.disabled = false;
            void this.loadStatus().catch(() => undefined);
        }
    }

    private async loadFile(f: File): Promise<void> {
        try {
            this.showTrace(JSON.parse(await f.text()) as HuginOutputs);
            this.stepper.reset();
            this.progress.textContent = `Loaded ${f.name}`;
            this.clearError();
        } catch (err) {
            this.showError(err);
        }
    }

    private showTrace(out: HuginOutputs): void {
        const view = this.ensureView();

        view.setModel(NetHugin.model(out, out.model === undefined ? this.modelShape : {}));
        view.setTrace(NetHugin.trace(out));
        this.modelShown = true;
        this.measures.replaceChildren(MeasurementsTable.render(view.getMeasurements(), out.notes ?? []));
    }

}
