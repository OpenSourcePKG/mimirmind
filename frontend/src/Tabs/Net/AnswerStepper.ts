import type {HuginOutputs} from 'jsngraph/netview';
import type {TraceRequest} from '../../Types/HuginTypes.js';
import {Dom} from '../../Ui/Dom.js';
import {PieceText} from './PieceText.js';

interface TopToken {
    id: number;
    piece: string;
    prob: number;
    /** EOS / end of turn: an answer ends here. */
    stop?: boolean;
}

interface Step {
    /** Token ids of this forward's input. */
    inputIds: number[];
    /** Its trace; dropped for older steps to bound memory, re-traced on demand. */
    out: HuginOutputs | null;
    /** The token it predicts (greedy): the next answer token. */
    token: TopToken;
}

export interface AnswerStepperHost {
    trace(req: TraceRequest): Promise<HuginOutputs>;
    show(out: HuginOutputs): void;
    setBusy(busy: boolean, message: string): void;
    error(err: unknown): void;
}

/**
 * Step-by-step answer for Net view: every step is one more forward pass
 * with the previously predicted (greedy) token appended, so the answer grows
 * token by token and each token's run through the blocks can be shown.
 * Click a token to show the trace that produced it.
 */
export class AnswerStepper {

    public readonly element: HTMLElement;

    private static readonly keepTraces = 12;

    private readonly answer: HTMLElement = Dom.el('div', {class: 'answer-text'});
    private readonly chips: HTMLElement = Dom.el('div', {class: 'answer-chips'});
    private readonly nextBtn: HTMLButtonElement;
    private readonly runBtn: HTMLButtonElement;
    private readonly stopBtn: HTMLButtonElement;
    private readonly runLength: HTMLSelectElement = Dom.el('select', {title: 'Tokens per run'},
        Dom.el('option', {value: '8'}, '8'), Dom.el('option', {value: '16', selected: true}, '16'),
        Dom.el('option', {value: '32'}, '32'), Dom.el('option', {value: '64'}, '64'));
    private steps: Step[] = [];
    private selected = -1;
    private busy = false;
    private running = false;
    private abort = false;

    public constructor(private readonly host: AnswerStepperHost) {
        this.nextBtn = Dom.button('Next token', 'secondary', () => void this.next());
        this.runBtn = Dom.button('Run', 'primary', () => void this.run());
        this.stopBtn = Dom.button('Stop', 'secondary', () => {
            this.abort = true;
        });
        this.element = Dom.el('section', {class: 'answer', hidden: true},
            Dom.el('div', {class: 'answer-head'},
                Dom.el('h3', {}, 'Answer, step by step'),
                Dom.el('span', {class: 'muted answer-hint'}, 'Each step is one forward pass with the predicted token appended. Click a token to see its trace.'),
                Dom.el('div', {class: 'answer-actions'}, this.nextBtn,
                    Dom.el('label', {class: 'answer-run'}, this.runBtn, this.runLength, Dom.el('span', {}, 'tokens')),
                    this.stopBtn)),
            this.answer, this.chips);
        this.updateButtons();
    }

    /** A fresh trace of a prompt: step 0. */
    public start(out: HuginOutputs): void {
        const step = AnswerStepper.stepOf(out);

        this.steps = step === null ? [] : [step];
        this.selected = this.steps.length - 1;
        this.element.hidden = this.steps.length === 0;
        this.render();
    }

    public reset(): void {
        this.steps = [];
        this.selected = -1;
        this.element.hidden = true;
        this.render();
    }

    public isBusy(): boolean {
        return this.busy || this.running;
    }

    private static stepOf(out: HuginOutputs, inputIds?: number[]): Step | null {
        const ids = (out.tokenize as {ids?: number[]} | undefined)?.ids ?? inputIds;
        const top = (out.next_token as {top?: TopToken[]} | undefined)?.top?.[0];

        if (ids === undefined || top === undefined) {
            return null;
        }

        return {inputIds: ids, out, token: top};
    }

    private finished(): boolean {
        const last = this.steps.at(-1);

        return last === undefined || last.token.stop === true;
    }

    private async next(): Promise<boolean> {
        const last = this.steps.at(-1);

        if (this.busy || last === undefined || this.finished()) {
            return false;
        }

        this.setBusy(true, `Step ${this.steps.length + 1}…`);

        try {
            const ids = [...last.inputIds, last.token.id];
            const out = await this.host.trace({tokens: ids});
            const step = AnswerStepper.stepOf(out, ids);

            if (step === null) {
                throw new Error('trace returned no next-token prediction');
            }

            this.steps.push(step);
            this.selected = this.steps.length - 1;
            this.prune();
            this.host.show(out);
            this.render();

            return true;
        } catch (err) {
            this.host.error(err);

            return false;
        } finally {
            this.setBusy(false, '');
        }
    }

    private async run(): Promise<void> {
        if (this.running) {
            return;
        }

        const n = Number(this.runLength.value);

        this.abort = false;
        this.running = true;
        this.updateButtons();

        try {
            for (let i = 0; i < n && !this.abort && !this.finished(); i++) {
                if (!await this.next()) {
                    break;
                }
            }
        } finally {
            this.running = false;
            this.abort = false;
            this.updateButtons();
        }
    }

    private async select(index: number): Promise<void> {
        const step = this.steps[index];

        if (step === undefined || this.busy || this.running) {
            return;
        }

        this.selected = index;
        this.render();

        if (step.out !== null) {
            this.host.show(step.out);

            return;
        }

        this.setBusy(true, `Re-tracing step ${index + 1}…`);

        try {
            step.out = await this.host.trace({tokens: step.inputIds});
            this.prune();
            this.host.show(step.out);
        } catch (err) {
            this.host.error(err);
        } finally {
            this.setBusy(false, '');
        }
    }

    /** Keep the newest traces and the selected one; older ones are re-traced on click. */
    private prune(): void {
        const keepFrom = this.steps.length - AnswerStepper.keepTraces;

        this.steps.forEach((s, i) => {
            if (i < keepFrom && i !== this.selected) {
                s.out = null;
            }
        });
    }

    private setBusy(busy: boolean, message: string): void {
        this.busy = busy;
        this.host.setBusy(busy, message);
        this.updateButtons();
    }

    private updateButtons(): void {
        const done = this.finished();

        this.nextBtn.disabled = this.busy || this.running || done;
        this.runBtn.disabled = this.busy || this.running || done;
        this.stopBtn.disabled = !this.running;
    }

    private render(): void {
        const answerTokens = this.steps.filter((s) => s.token.stop !== true).map((s) => s.token.piece);

        this.answer.replaceChildren();
        Dom.append(this.answer, [
            answerTokens.length === 0 ? Dom.el('span', {class: 'muted'}, '—') : PieceText.decode(answerTokens),
            this.finished() && this.steps.length > 0 ? Dom.el('span', {class: 'answer-end'}, 'end of answer') : null
        ]);

        this.chips.replaceChildren(...this.steps.map((s, i) => {
            const label = s.token.stop === true ? s.token.piece : PieceText.decode([s.token.piece]);
            const chip = Dom.el('button', {
                type: 'button',
                class: `answer-chip${i === this.selected ? ' selected' : ''}${s.token.stop === true ? ' stop' : ''}`,
                title: `Step ${i + 1}: ${s.token.piece} (${(s.token.prob * 100).toFixed(1)} %)`
            },
            Dom.el('span', {class: 'chip-text'}, label.replace(/\n/gu, '↵').replace(/ /gu, '·') || '∅'),
            Dom.el('span', {class: 'chip-prob'}, `${Math.round(s.token.prob * 100)}%`));

            chip.style.setProperty('--p', String(s.token.prob));
            chip.addEventListener('click', () => void this.select(i));

            return chip;
        }));
        this.updateButtons();
    }

}
