import {Dom} from './Dom.js';
import {Format} from './Format.js';

/**
 * Renders arbitrary JSON as nested definition lists. Used for engine
 * routes whose shape is rich and still evolving (/v1/system/status,
 * /v1/system/memory). Keys ending in `bytes` are shown human-readable.
 */
export class JsonTree {

    public static render(value: unknown, key = ''): Node {
        if (value === null || typeof value !== 'object') {
            return Dom.el('span', {class: 'json-leaf'}, JsonTree.leafText(value, key));
        }

        if (Array.isArray(value)) {
            return JsonTree.renderArray(value);
        }

        const dl = Dom.el('dl', {class: 'json-object'});

        for (const [k, v] of Object.entries(value as Record<string, unknown>)) {
            dl.append(Dom.el('dt', {}, k), Dom.el('dd', {}, JsonTree.render(v, k)));
        }

        return dl;
    }

    private static renderArray(value: unknown[]): Node {
        if (value.length === 0) {
            return Dom.el('span', {class: 'json-leaf muted'}, '[]');
        }

        const list = Dom.el('ol', {class: 'json-array'});

        for (const item of value) {
            list.append(Dom.el('li', {}, JsonTree.render(item)));
        }

        return list;
    }

    private static leafText(value: unknown, key: string): string {
        if (typeof value === 'number') {
            return key.endsWith('bytes') ? `${Format.bytes(value)} (${Format.int(value)})` : Format.int(value);
        }

        return String(value);
    }

}
