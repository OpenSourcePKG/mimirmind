import type {SystemService} from '../Api/SystemService.js';
import {JsonTree} from '../Ui/JsonTree.js';
import {Tab} from '../Ui/Tab.js';

/**
 * Categorized RAM/VRAM breakdown from `/v1/system/memory` (8.16): weights,
 * paged KV, session, scratch, external residual, fragmentation. Rendered
 * as a tree for now; stacked bars follow once the shape is frozen.
 */
export class MemoryTab extends Tab {

    public readonly id = 'memory';
    public readonly title = 'Memory';
    protected override readonly pollMs = 10000;

    public constructor(private readonly system: SystemService) {
        super();
    }

    protected async load(): Promise<void> {
        this.body.replaceChildren(JsonTree.render(await this.system.memory()));
    }

}
