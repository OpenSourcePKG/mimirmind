import {NGraph} from 'jsngraph/graph';
import type {ModelService} from '../Api/ModelService.js';
import type {SessionService} from '../Api/SessionService.js';
import type {SystemService} from '../Api/SystemService.js';
import {ColorScheme} from '../Ui/ColorScheme.js';
import {Dom} from '../Ui/Dom.js';
import {Tab} from '../Ui/Tab.js';
import {TopologyGraphData} from './Topology/TopologyGraphData.js';
import type {TopologyGraph} from './Topology/TopologyGraphData.js';

/**
 * Live topology (8.34.12) as a jsNGraph NGraph: engine → served models →
 * API keys with an open session; running requests light up the edges.
 */
export class TopologyTab extends Tab {

    public readonly id = 'topology';
    public readonly title = 'Topology';
    protected override readonly pollMs = 3000;

    private readonly canvas: HTMLElement = Dom.el('div', {class: 'topo-canvas'});
    private graph: NGraph | null = null;
    private last: TopologyGraph | null = null;

    public constructor(
        private readonly models: ModelService,
        private readonly sessions: SessionService,
        private readonly system: SystemService
    ) {
        super();
        this.body.append(
            Dom.el('p', {class: 'muted'}, 'Engine in the centre, models around it, API keys with an open session outside. '
                + 'Edges turn red and animate with running requests; dashed = used in this session, idle now. Click a node for details.'),
            this.canvas);
        ColorScheme.watch((scheme) => this.graph?.setTheme(scheme));
    }

    public override hide(): void {
        super.hide();
        this.graph?.pause();
    }

    protected async load(): Promise<void> {
        const [models, active, slots] = await Promise.all([
            this.models.list(), this.sessions.active(), this.slotsTotal()]);
        const next = TopologyGraphData.build(models, active.sessions, slots);
        const graph = this.ensureGraph();

        graph.resume();

        if (TopologyGraphData.sameShape(this.last, next)) {
            next.nodes.forEach((n) => graph.updateNode(n.id, n));
            next.edges.forEach((e) => graph.updateEdge(e.id, e));
        } else {
            graph.setData(next.nodes, next.edges);
            graph.fit({animate: this.last !== null});
        }

        this.last = next;
    }

    private ensureGraph(): NGraph {
        if (this.graph === null) {
            this.graph = new NGraph(this.canvas, {theme: ColorScheme.current(), layoutMode: 'radial', panZoom: true});
        }

        return this.graph;
    }

    /** Batcher capacity from the newest load sample; null on engines without the sampler. */
    private async slotsTotal(): Promise<number | null> {
        try {
            const samples = (await this.system.timeseries(60)).samples;

            return samples.length === 0 ? null : samples[samples.length - 1].slots_total ?? null;
        } catch {
            return null;
        }
    }

}
