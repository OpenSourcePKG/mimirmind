import type {NGraphEdgeData, NGraphNodeData, NodeKind} from 'jsngraph/graph';
import type {ModelEntry, ModelsResponse} from '../../Types/ModelTypes.js';
import type {SessionEntry} from '../../Types/SessionTypes.js';

/** Nodes + edges of the live topology, built from the admin routes (pure, no DOM). */
export interface TopologyGraph {
    nodes: NGraphNodeData[];
    edges: NGraphEdgeData[];
}

/**
 * Engine hub in the centre, the served models on ring 1, the API keys with an
 * open session on ring 2. Edges carry the running requests (load colours
 * them green → red and animates them while requests run).
 */
export class TopologyGraphData {

    /** `slotsTotal`: serving capacity of the default chat model (batcher), if known. */
    public static build(models: ModelsResponse, sessions: SessionEntry[], slotsTotal: number | null): TopologyGraph {
        const capacity = Math.max(1, slotsTotal ?? 16);
        const running = models.models.reduce((n, m) => n + m.running_requests, 0);
        const nodes: NGraphNodeData[] = [{
            id: 'engine', label: 'mimirmind', kind: 'router', ring: 0, status: 'ok',
            sublabel: `${running} running`, load: Math.min(1, running / capacity),
            meta: {started: models.started_at, mode: models.pool_mode ? 'model pool' : 'eager'}
        }];
        const edges: NGraphEdgeData[] = [];

        for (const m of models.models) {
            const load = Math.min(1, m.running_requests / capacity);

            nodes.push({
                id: `m:${m.id}`, label: m.title, kind: TopologyGraphData.kindOf(m), ring: 1,
                status: m.loaded ? 'ok' : 'warning', load, pulse: m.running_requests > 0,
                sublabel: `${m.task}${m.default ? ' · default' : ''}${m.running_requests > 0 ? ` · ${m.running_requests} running` : ''}`,
                badge: m.running_requests > 0 ? m.running_requests : '',
                meta: {
                    id: m.id, task: m.task, state: m.loaded ? 'loaded' : 'not loaded',
                    'requests since start': String(m.requests_since_boot)
                }
            });
            edges.push({id: `e:${m.id}`, source: 'engine', target: `m:${m.id}`, load, animated: m.running_requests > 0});
        }

        const known = new Set(models.models.map((m) => m.id));

        for (const s of sessions) {
            const perModel = new Map<string, number>();

            for (const r of s.requests_detail ?? []) {
                if (r.status === 'running') {
                    perModel.set(r.model, (perModel.get(r.model) ?? 0) + 1);
                }
            }

            nodes.push({
                id: `k:${s.key_id}`, label: s.key_name, kind: 'agent', ring: 2, status: s.errors > 0 ? 'warning' : 'ok',
                pulse: s.running_requests > 0,
                sublabel: `${s.tenant_id} · ${s.requests} req`,
                meta: {
                    session: s.session_id, since: s.started_at,
                    tokens: `${s.prompt_tokens} in / ${s.completion_tokens} out`, errors: String(s.errors)
                }
            });

            const used = new Set([...s.models, ...perModel.keys()]);

            for (const model of used) {
                if (!known.has(model)) {
                    continue;
                }

                const n = perModel.get(model) ?? 0;

                edges.push({
                    id: `s:${s.key_id}:${model}`, source: `k:${s.key_id}`, target: `m:${model}`,
                    load: Math.min(1, n / capacity), animated: n > 0, dashed: n === 0, directed: true
                });
            }
        }

        return {nodes, edges};
    }

    /** Same node and edge ids → the graph can be patched instead of rebuilt. */
    public static sameShape(a: TopologyGraph | null, b: TopologyGraph): boolean {
        if (a === null || a.nodes.length !== b.nodes.length || a.edges.length !== b.edges.length) {
            return false;
        }

        const ids = (g: TopologyGraph): string => [...g.nodes.map((n) => n.id), '|', ...g.edges.map((e) => e.id)].join(',');

        return ids(a) === ids(b);
    }

    private static kindOf(m: ModelEntry): NodeKind {
        switch (m.task) {
            case 'chat': return 'server';
            case 'embed':
            case 'rerank': return 'database';
            case 'decide':
            case 'systemone': return 'agent';
            default: return 'generic';
        }
    }

}
