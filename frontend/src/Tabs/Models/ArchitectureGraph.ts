import type {ModelFlowData, ModelGraphData, ModelModuleData} from 'jsngraph/modelview';
import type {ModelArchitecture} from '../../Types/ArchitectureTypes.js';

/**
 * Turns a model's sizes (GET /v1/admin/models/{id}/architecture) into a
 * jsNGraph ModelView graph with three levels:
 *   0  tokens → embedding → decoder stack ×N → norm → LM head
 *   1  the stack opened into one layer group per block kind (hybrid models:
 *      linear + full attention, Gemma: sliding + global), with its count
 *   2  each layer opened into norm → mixer → norm → MLP / MoE, with the
 *      residual paths
 */
export class ArchitectureGraph {

    public static build(a: ModelArchitecture): ModelGraphData {
        const kinds = ArchitectureGraph.kindCounts(a.block_kinds);
        const modules: ModelModuleData[] = [
            {id: 'in', kind: 'input', label: 'Tokens', detail: {context: a.context}},
            {id: 'emb', kind: 'embedding', label: 'Token embedding', sublabel: `d_model ${a.d_model}`,
                detail: {shape: `[vocab, ${a.d_model}]`}},
            {id: 'stack', kind: 'block', label: 'Decoder stack', sublabel: a.architecture, repeat: a.blocks,
                detail: {blocks: a.blocks, d_model: a.d_model, pattern: ArchitectureGraph.pattern(a.block_kinds)}},
            {id: 'norm', kind: 'norm', label: 'Final RMSNorm'},
            {id: 'head', kind: 'head', label: 'LM head', detail: {shape: `[${a.d_model}, vocab]`}},
            {id: 'out', kind: 'output', label: 'Next token'}
        ];
        const flows: ModelFlowData[] = [{source: 'in', target: 'emb', animated: true}];
        let prev = 'emb';
        let skipFrom: string | null = null;   // residual around the previous MLP

        for (const [kind, count] of kinds) {
            const g = `L-${kind}`;

            modules.push(
                {id: g, kind: 'block', label: ArchitectureGraph.layerLabel(kind), repeat: count, parent: 'stack', level: 1,
                    detail: {blocks: count}},
                {id: `${g}-n1`, kind: 'norm', label: 'RMSNorm', parent: g, level: 2},
                {id: `${g}-mix`, kind: 'attention', label: ArchitectureGraph.mixerLabel(kind, a), parent: g, level: 2,
                    sublabel: kind === 'linear' ? 'GatedDeltaNet' : `${a.heads} heads · ${ArchitectureGraph.kvHeads(a, kind)} KV`,
                    detail: ArchitectureGraph.mixerDetail(kind, a)},
                {id: `${g}-n2`, kind: 'norm', label: 'RMSNorm', parent: g, level: 2},
                {id: `${g}-ffn`, kind: 'mlp', parent: g, level: 2,
                    label: a.experts > 0 ? `MoE ${a.experts} experts` : 'MLP',
                    sublabel: a.experts > 0 ? `top-${a.experts_per_token}` : `ffn ${a.ffn}`,
                    detail: ArchitectureGraph.ffnDetail(a)});
            if (skipFrom !== null) {
                flows.push({source: skipFrom, target: `${g}-n1`, kind: 'residual'});
            }

            flows.push(
                {source: prev, target: `${g}-n1`, animated: true},
                {source: `${g}-n1`, target: `${g}-mix`},
                {source: `${g}-mix`, target: `${g}-n2`},
                {source: `${g}-n2`, target: `${g}-ffn`},
                {source: prev, target: `${g}-n2`, kind: 'residual', label: 'residual'});
            prev = `${g}-ffn`;
            skipFrom = `${g}-n2`;
        }

        if (skipFrom !== null) {
            flows.push({source: skipFrom, target: 'norm', kind: 'residual'});
        }

        flows.push(
            {source: prev, target: 'norm', animated: true},
            {source: 'norm', target: 'head'},
            {source: 'head', target: 'out', animated: true});

        return {modules, flows};
    }

    /** Distinct block kinds in order of first appearance, with their count. */
    private static kindCounts(kinds: string[]): Map<string, number> {
        const out = new Map<string, number>();

        for (const k of kinds.length === 0 ? ['full'] : kinds) {
            out.set(k, (out.get(k) ?? 0) + 1);
        }

        return out;
    }

    /** "3× linear, 1× full" repeating unit, or the plain list when there is none. */
    private static pattern(kinds: string[]): string {
        const runs: string[] = [];
        let i = 0;

        while (i < kinds.length && runs.length < 4) {
            let j = i;

            while (j < kinds.length && kinds[j] === kinds[i]) {
                j++;
            }

            runs.push(`${j - i}× ${kinds[i]}`);
            i = j;
        }

        return runs.join(', ') + (i < kinds.length ? ', …' : '');
    }

    private static layerLabel(kind: string): string {
        switch (kind) {
            case 'linear': return 'Linear-attention layer';
            case 'sliding': return 'Sliding-window layer';
            case 'global': return 'Global-attention layer';
            default: return 'Attention layer';
        }
    }

    private static mixerLabel(kind: string, a: ModelArchitecture): string {
        switch (kind) {
            case 'linear': return 'Linear attention';
            case 'sliding': return `Sliding attention (${a.sliding_window})`;
            default: return 'Self-attention';
        }
    }

    private static kvHeads(a: ModelArchitecture, kind: string): number {
        const per = a.kv_heads_per_block;

        if (per === undefined) {
            return a.kv_heads;
        }

        const i = a.block_kinds.indexOf(kind);

        return i >= 0 && i < per.length ? per[i] : a.kv_heads;
    }

    private static mixerDetail(kind: string, a: ModelArchitecture): Record<string, string | number> {
        if (kind === 'linear') {
            return {type: 'GatedDeltaNet (recurrent state, no KV cache)'};
        }

        return {heads: a.heads, kv_heads: ArchitectureGraph.kvHeads(a, kind), head_dim: a.head_dim,
            ...(kind === 'sliding' ? {window: a.sliding_window} : {})};
    }

    private static ffnDetail(a: ModelArchitecture): Record<string, string | number> {
        if (a.experts === 0) {
            return {ffn: a.ffn};
        }

        return {experts: a.experts, per_token: a.experts_per_token, expert_ffn: a.expert_ffn,
            ...(a.shared_expert_ffn > 0 ? {shared_expert_ffn: a.shared_expert_ffn} : {})};
    }

}
