import type {HuginStatus} from '../../Types/HuginTypes.js';
import {Dom} from '../../Ui/Dom.js';

/** One line about the Hugin daemon: configured / reachable / attached / busy. */
export class HuginStatusLine {

    public static render(s: HuginStatus): HTMLElement {
        const [cls, label] = HuginStatusLine.badge(s);
        const line = Dom.el('p', {class: 'net-status'}, Dom.el('span', {class: `badge ${cls}`}, label));

        if (!s.configured) {
            line.append(' Set server.admin.hugin.socket and run `hugin --listen <socket> --attach <weights socket>` beside the engine.');
        } else if (!s.reachable) {
            line.append(` ${s.error ?? 'Hugin daemon not reachable.'}`);
        } else if (s.busy) {
            line.append(' A trace is running.');
        } else if (s.daemon !== undefined) {
            const d = s.daemon;
            const model = d.model === '' ? '' : ` · ${d.model.split('/').pop() ?? d.model}`;

            line.append(d.resident
                ? ` Attached${model} · releases after ${d.idle_release_seconds - d.idle_seconds} s idle`
                : ` Idle, no memory held${model} · the next trace attaches to the weights (a few seconds)`);
        }

        return line;
    }

    private static badge(s: HuginStatus): [string, string] {
        if (!s.configured) {
            return ['badge-revoked', 'not configured'];
        }

        if (!s.reachable) {
            return ['badge-revoked', 'unreachable'];
        }

        if (s.busy) {
            return ['badge-busy', 'busy'];
        }

        return s.daemon?.resident === true ? ['badge-active', 'attached'] : ['badge', 'idle'];
    }

}
