//! Pure capability-partition algorithms over the owned graph IR.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};

use onnx_runtime_ir::{Graph, NodeId, ValueId};

use crate::registry::CompilePartitionClass;

/// A source region whose expanded intermediates may never cross an EP claim.
/// The producer/consumer classifier owns this structural promise; partitioning
/// does not know operator names or model identities.
pub(crate) struct AtomicRegion {
    pub nodes: Vec<NodeId>,
    pub internal_values: Vec<ValueId>,
    pub certifiable: bool,
}

/// Return complete regions that lost their atomic claim, including every
/// overlapping region. Callers remove these nodes from support and repartition;
/// deleting holes from an existing convex claim would itself be unsafe.
pub(crate) fn broken_atomic_region_nodes(
    graph: &Graph,
    clusters: &[Vec<NodeId>],
    regions: &[AtomicRegion],
    enabled: bool,
) -> HashSet<NodeId> {
    if regions.is_empty() {
        return HashSet::new();
    }
    let owners: HashMap<_, _> = clusters
        .iter()
        .enumerate()
        .flat_map(|(owner, nodes)| nodes.iter().map(move |&node| (node, owner)))
        .collect();
    let mut declined = HashSet::new();
    for region in regions {
        let owner = region.nodes.first().and_then(|node| owners.get(node));
        let complete = enabled
            && region.certifiable
            && owner.is_some()
            && region.nodes.iter().all(|node| owners.get(node) == owner);
        let internal = complete
            && region.internal_values.iter().all(|value| {
                !graph.outputs.contains(value)
                    && graph
                        .consumers(*value)
                        .iter()
                        .all(|node| owners.get(node) == owner)
            });
        if !internal {
            declined.extend(region.nodes.iter().copied());
        }
    }
    loop {
        let before = declined.len();
        for region in regions {
            if region.nodes.iter().any(|node| declined.contains(node)) {
                declined.extend(region.nodes.iter().copied());
            }
        }
        if declined.len() == before {
            break;
        }
    }
    declined
}

pub(crate) fn build_contiguous_clusters(
    order: &[NodeId],
    supported: &[bool],
    float64: &[bool],
    compile_class: &[CompilePartitionClass],
) -> Vec<Vec<NodeId>> {
    debug_assert_eq!(order.len(), supported.len());
    debug_assert_eq!(order.len(), compile_class.len());
    let mut clusters = Vec::new();
    let mut start = 0usize;
    while start < supported.len() {
        while start < supported.len() && !supported[start] {
            start += 1;
        }
        if start == supported.len() {
            break;
        }
        let mut end = start + 1;
        while end < supported.len() && supported[end] && float64[end] == float64[start] {
            end += 1;
        }
        clusters.push(order[start..end].to_vec());
        start = end;
    }
    clusters
}

/// Prefer convex edge groups; use topological runs to reduce fragmentation or break cycles.
/// A set S is convex iff no outside node lies on a path between two members of S.
pub(crate) fn build_convex_clusters(
    graph: &Graph,
    order: &[NodeId],
    supported: &[bool],
    float64: &[bool],
    compile_class: &[CompilePartitionClass],
) -> Vec<Vec<NodeId>> {
    let positions: HashMap<NodeId, usize> = order
        .iter()
        .enumerate()
        .map(|(index, &node)| (node, index))
        .collect();
    let succ = order
        .iter()
        .map(|&node| {
            graph
                .successors(node)
                .into_iter()
                .filter_map(|successor| positions.get(&successor).copied())
                .collect()
        })
        .collect::<Vec<Vec<_>>>();
    let pred = order
        .iter()
        .map(|&node| {
            graph
                .predecessors(node)
                .into_iter()
                .filter_map(|predecessor| positions.get(&predecessor).copied())
                .collect()
        })
        .collect::<Vec<Vec<_>>>();
    cluster_edges(supported, float64, compile_class, &succ, &pred)
        .into_iter()
        .map(|cluster| cluster.into_iter().map(|index| order[index]).collect())
        .collect()
}

/// Keep proven operator regions intact while partitioning the remaining graph.
/// Regions must be supported, dtype-homogeneous, disjoint and convex. A cyclic region
/// quotient falls back to ordinary partitioning without changing graph semantics.
pub(crate) fn build_convex_clusters_with_regions(
    graph: &Graph,
    order: &[NodeId],
    supported: &[bool],
    float64: &[bool],
    compile_class: &[CompilePartitionClass],
    regions: &[Vec<NodeId>],
) -> Vec<Vec<NodeId>> {
    let positions: HashMap<_, _> = order
        .iter()
        .enumerate()
        .map(|(i, &node)| (node, i))
        .collect();
    let successors: Vec<Vec<usize>> = order
        .iter()
        .map(|&node| {
            graph
                .successors(node)
                .into_iter()
                .filter_map(|next| positions.get(&next).copied())
                .collect()
        })
        .collect();
    let ordered = successors
        .iter()
        .enumerate()
        .all(|(i, next)| next.iter().all(|&j| i < j));
    let mut covered = vec![false; order.len()];
    let mut units = Vec::new();
    for region in regions {
        let Some(mut nodes) = region
            .iter()
            .map(|n| positions.get(n).copied())
            .collect::<Option<Vec<_>>>()
        else {
            continue;
        };
        nodes.sort_unstable();
        nodes.dedup();
        let Some(&first) = nodes.first() else {
            continue;
        };
        if nodes
            .iter()
            .any(|&i| covered[i] || !supported[i] || float64[i] != float64[first])
        {
            continue;
        }
        let last = *nodes.last().unwrap();
        let members: HashSet<_> = nodes.iter().copied().collect();
        let mut pending: Vec<_> = nodes
            .iter()
            .flat_map(|&i| successors[i].iter().copied())
            .filter(|i| !members.contains(i))
            .collect();
        let mut visited = vec![false; order.len()];
        let mut convex = true;
        while let Some(node) = pending.pop() {
            if ordered && node > last {
                continue;
            }
            if members.contains(&node) {
                convex = false;
                break;
            }
            if visited[node] {
                continue;
            }
            visited[node] = true;
            pending.extend(successors[node].iter().copied());
        }
        if !convex {
            continue;
        }
        for &i in &nodes {
            covered[i] = true;
        }
        units.push(nodes);
    }
    if units.is_empty() {
        return build_convex_clusters(graph, order, supported, float64, compile_class);
    }
    units.extend((0..order.len()).filter(|&i| !covered[i]).map(|i| vec![i]));
    let mut owner = vec![0; order.len()];
    for (unit, nodes) in units.iter().enumerate() {
        for &node in nodes {
            owner[node] = unit;
        }
    }
    let mut edges = vec![HashSet::new(); units.len()];
    let mut indegree = vec![0usize; units.len()];
    for (node, next) in successors.iter().enumerate() {
        for &next in next {
            let (a, b) = (owner[node], owner[next]);
            if a != b && edges[a].insert(b) {
                indegree[b] += 1;
            }
        }
    }
    let mut ready = BinaryHeap::new();
    for (i, nodes) in units.iter().enumerate() {
        if indegree[i] == 0 {
            ready.push(Reverse((nodes[0], i)));
        }
    }
    let mut topology = Vec::with_capacity(units.len());
    while let Some(Reverse((_, unit))) = ready.pop() {
        topology.push(unit);
        for &next in &edges[unit] {
            indegree[next] -= 1;
            if indegree[next] == 0 {
                ready.push(Reverse((units[next][0], next)));
            }
        }
    }
    if topology.len() != units.len() {
        return build_convex_clusters(graph, order, supported, float64, compile_class);
    }
    let mut remap = vec![0; units.len()];
    for (position, &unit) in topology.iter().enumerate() {
        remap[unit] = position;
    }
    let next: Vec<Vec<usize>> = topology
        .iter()
        .map(|&unit| {
            let mut next: Vec<_> = edges[unit].iter().map(|&i| remap[i]).collect();
            next.sort_unstable();
            next
        })
        .collect();
    let mut previous = vec![Vec::new(); units.len()];
    for (i, next) in next.iter().enumerate() {
        for &j in next {
            previous[j].push(i);
        }
    }
    let ok: Vec<_> = topology.iter().map(|&i| supported[units[i][0]]).collect();
    let wide: Vec<_> = topology.iter().map(|&i| float64[units[i][0]]).collect();
    let classes: Vec<_> = topology
        .iter()
        .map(|&i| {
            units[i]
                .iter()
                .map(|&node| compile_class[node])
                .reduce(CompilePartitionClass::join)
                .expect("partition units are nonempty")
        })
        .collect();
    cluster_edges(&ok, &wide, &classes, &next, &previous)
        .into_iter()
        .map(|cluster| {
            let mut expanded: Vec<_> = cluster
                .into_iter()
                .flat_map(|i| units[topology[i]].iter().copied())
                .collect();
            expanded.sort_unstable();
            expanded.into_iter().map(|i| order[i]).collect()
        })
        .collect()
}

pub(crate) fn infer_layer_boundary_values(
    graph: &Graph,
    order: &[NodeId],
    attention_anchors: &[NodeId],
) -> HashSet<ValueId> {
    let positions: HashMap<NodeId, usize> = order
        .iter()
        .enumerate()
        .map(|(index, &node)| (node, index))
        .collect();
    let anchors = attention_anchors
        .iter()
        .filter_map(|node| positions.get(node).copied())
        .collect::<Vec<_>>();
    let op_types = order
        .iter()
        .map(|&node| graph.node(node).op_type.clone())
        .collect::<Vec<_>>();
    let successors = order
        .iter()
        .map(|&node| {
            graph
                .successors(node)
                .into_iter()
                .filter_map(|successor| positions.get(&successor).copied())
                .collect()
        })
        .collect::<Vec<Vec<_>>>();
    let predecessors = order
        .iter()
        .map(|&node| {
            graph
                .predecessors(node)
                .into_iter()
                .filter_map(|predecessor| positions.get(&predecessor).copied())
                .collect()
        })
        .collect::<Vec<Vec<_>>>();
    infer_boundary_indices(&op_types, &successors, &predecessors, &anchors)
        .unwrap_or_default()
        .into_iter()
        .filter_map(|index| graph.node(order[index]).outputs.first().copied().flatten())
        .collect()
}

pub(crate) fn split_annotated_layer_clusters(
    graph: &Graph,
    clusters: Vec<Vec<NodeId>>,
    layer_boundary_outputs: &HashSet<ValueId>,
    layers_per_partition: usize,
) -> Vec<Vec<NodeId>> {
    let mut split = Vec::with_capacity(clusters.len());
    for cluster in clusters {
        let total_layer_ends = cluster
            .iter()
            .filter(|&&node| {
                graph
                    .node(node)
                    .outputs
                    .iter()
                    .flatten()
                    .any(|output| layer_boundary_outputs.contains(output))
            })
            .count();
        let mut part = Vec::new();
        let mut layers_in_part = 0usize;
        let mut seen_layer_ends = 0usize;
        for node in cluster {
            part.push(node);
            let layer_end = graph
                .node(node)
                .outputs
                .iter()
                .flatten()
                .any(|output| layer_boundary_outputs.contains(output));
            if layer_end {
                layers_in_part += 1;
                seen_layer_ends += 1;
                // Avoid stranding trailing nodes (such as the final layer, RMSNorm, and lm_head)
                // in a tiny extra partition when `total_layer_ends` is a multiple of the span.
                if layers_in_part == layers_per_partition && seen_layer_ends < total_layer_ends {
                    split.push(std::mem::take(&mut part));
                    layers_in_part = 0;
                }
            }
        }
        if !part.is_empty() {
            split.push(part);
        }
    }
    split
}

fn infer_boundary_indices(
    op_types: &[String],
    successors: &[Vec<usize>],
    predecessors: &[Vec<usize>],
    attention_anchors: &[usize],
) -> Option<Vec<usize>> {
    if attention_anchors.len() < 2 {
        return None;
    }
    let mut boundaries = Vec::with_capacity(attention_anchors.len() - 1);
    for pair in attention_anchors.windows(2) {
        let (current, next) = (pair[0], pair[1]);
        let mut downstream = vec![false; op_types.len()];
        let mut stack = vec![current];
        while let Some(index) = stack.pop() {
            for &successor in &successors[index] {
                if successor <= next && !downstream[successor] {
                    downstream[successor] = true;
                    stack.push(successor);
                }
            }
        }
        let mut upstream = vec![false; op_types.len()];
        let mut stack = vec![next];
        while let Some(index) = stack.pop() {
            for &predecessor in &predecessors[index] {
                if predecessor >= current && !upstream[predecessor] {
                    upstream[predecessor] = true;
                    stack.push(predecessor);
                }
            }
        }
        boundaries.push(
            (current + 1..next)
                .rev()
                .find(|&index| op_types[index] == "Add" && downstream[index] && upstream[index])?,
        );
    }
    Some(boundaries)
}

fn convex_bitsets(members: &[u64], descendants: &[u64], ancestors: &[u64]) -> bool {
    members
        .iter()
        .zip(descendants)
        .zip(ancestors)
        .all(|((&members, &descendants), &ancestors)| descendants & ancestors & !members == 0)
}

// Support, execution dtype and convexity define a claim region. A capture
// colour is not an execution barrier: PlanBuilder retains each actual node's
// CompileShapeSafety, and any EagerOnly node disables capture for that plan.
// Keep the original colours for independent all-Shapeless compaction below;
// joining connected supported regions must not coalesce unrelated eager arms.
fn cluster_edges(
    supported: &[bool],
    float64: &[bool],
    compile_class: &[CompilePartitionClass],
    succ: &[Vec<usize>],
    pred: &[Vec<usize>],
) -> Vec<Vec<usize>> {
    let n = supported.len();
    debug_assert_eq!(n, float64.len());
    debug_assert_eq!(n, compile_class.len());
    debug_assert_eq!(n, succ.len());
    debug_assert_eq!(n, pred.len());
    let words = n.div_ceil(64);
    let mut indeg: Vec<usize> = pred.iter().map(Vec::len).collect();
    let mut stack: Vec<usize> = (0..n).filter(|&index| indeg[index] == 0).collect();
    let mut order = Vec::with_capacity(n);
    while let Some(node) = stack.pop() {
        order.push(node);
        for &successor in &succ[node] {
            indeg[successor] -= 1;
            if indeg[successor] == 0 {
                stack.push(successor);
            }
        }
    }
    if order.len() != n {
        order = (0..n).collect();
    }

    let mut reach = vec![vec![0u64; words]; n];
    for &node in order.iter().rev() {
        for &successor in &succ[node] {
            bit_set(&mut reach[node], successor);
            let successor_reach = reach[successor].clone();
            bit_or_into(&mut reach[node], &successor_reach);
        }
    }

    // A cluster is convex exactly when every node both reachable from it and
    // able to reach it is already a member. Cache ancestor unions alongside
    // descendant unions so each tentative merge checks one bitset, not all nodes.
    let mut ancestor_bits = vec![vec![0u64; words]; n];
    for &node in &order {
        for &predecessor in &pred[node] {
            bit_set(&mut ancestor_bits[node], predecessor);
            let ancestors = ancestor_bits[predecessor].clone();
            bit_or_into(&mut ancestor_bits[node], &ancestors);
        }
    }

    let mut parent: Vec<usize> = (0..n).collect();
    let mut cluster_bits = vec![vec![0u64; words]; n];
    let mut reach_bits = vec![vec![0u64; words]; n];
    for index in 0..n {
        if supported[index] {
            bit_set(&mut cluster_bits[index], index);
            reach_bits[index] = reach[index].clone();
        }
    }

    let mut edges = Vec::new();
    for node in 0..n {
        if !supported[node] {
            continue;
        }
        for &successor in &succ[node] {
            if supported[successor] && float64[node] == float64[successor] {
                edges.push((node, successor));
            }
        }
    }
    let mut changed = true;
    while changed {
        changed = false;
        for &(left, right) in &edges {
            let left_root = uf_find(&mut parent, left);
            let right_root = uf_find(&mut parent, right);
            if left_root == right_root {
                continue;
            }
            let mut merged = cluster_bits[left_root].clone();
            bit_or_into(&mut merged, &cluster_bits[right_root]);
            let mut merged_reach = reach_bits[left_root].clone();
            bit_or_into(&mut merged_reach, &reach_bits[right_root]);
            let mut merged_ancestors = ancestor_bits[left_root].clone();
            bit_or_into(&mut merged_ancestors, &ancestor_bits[right_root]);
            if !convex_bitsets(&merged, &merged_reach, &merged_ancestors) {
                continue;
            }
            parent[right_root] = left_root;
            cluster_bits[left_root] = merged;
            reach_bits[left_root] = merged_reach;
            ancestor_bits[left_root] = merged_ancestors;
            changed = true;
        }
    }

    let mut grouped = HashMap::<usize, Vec<usize>>::new();
    for (node, &is_supported) in supported.iter().enumerate() {
        if is_supported {
            grouped
                .entry(uf_find(&mut parent, node))
                .or_default()
                .push(node);
        }
    }
    let mut clusters = grouped
        .into_values()
        .map(|mut cluster| {
            cluster.sort_unstable();
            cluster
        })
        .collect::<Vec<_>>();

    clusters.sort_by_key(|cluster| cluster[0]);

    // When every node in a large eager graph is supported under one float64
    // colour (e.g. Qwen4 target with an isolated 24-node ple_tokens state
    // component), merge small truly disconnected clusters into the main eager
    // cluster so they don't pay an extra ORT subgraph + mlx_eval round-trip.
    if clusters.len() > 1
        && supported.iter().all(|&s| s)
        && float64.iter().all(|&f| f == float64[0])
    {
        let mut main_idx = 0usize;
        for (ci, cluster) in clusters.iter().enumerate() {
            if cluster.len() > clusters[main_idx].len() {
                main_idx = ci;
            }
        }
        let main_is_large_eager = clusters[main_idx].len() > 64
            && clusters[main_idx]
                .iter()
                .any(|&node| compile_class[node] == CompilePartitionClass::Eager);
        let mut isolated_small = Vec::new();
        if main_is_large_eager {
            for (ci, cluster) in clusters.iter().enumerate() {
                if ci != main_idx && cluster.len() <= 64 {
                    let members: HashSet<usize> = cluster.iter().copied().collect();
                    let disconnected = cluster.iter().all(|&node| {
                        succ[node].iter().all(|s| members.contains(s))
                            && pred[node].iter().all(|p| members.contains(p))
                    });
                    if disconnected {
                        isolated_small.push(ci);
                    }
                }
            }
        }
        if !isolated_small.is_empty() {
            let mut merged_into_target = Vec::new();
            for &ci in &isolated_small {
                merged_into_target.extend_from_slice(&clusters[ci]);
            }
            clusters[main_idx].extend_from_slice(&merged_into_target);
            clusters[main_idx].sort_unstable();
            let drop_set: HashSet<usize> = isolated_small.into_iter().collect();
            let mut kept = Vec::with_capacity(clusters.len() - drop_set.len());
            for (ci, c) in clusters.into_iter().enumerate() {
                if !drop_set.contains(&ci) {
                    kept.push(c);
                }
            }
            clusters = kept;
            clusters.sort_by_key(|cluster| cluster[0]);
        }
    }

    let mut qid = vec![usize::MAX; n];
    for (cluster_id, cluster) in clusters.iter().enumerate() {
        for &node in cluster {
            qid[node] = cluster_id;
        }
    }
    let mut next = clusters.len();
    for id in &mut qid {
        if *id == usize::MAX {
            *id = next;
            next += 1;
        }
    }
    let mut qsucc = vec![HashSet::new(); next];
    let mut qindeg = vec![0usize; next];
    for node in 0..n {
        for &successor in &succ[node] {
            let (from, to) = (qid[node], qid[successor]);
            if from != to && qsucc[from].insert(to) {
                qindeg[to] += 1;
            }
        }
    }
    let mut stack: Vec<usize> = (0..next).filter(|&node| qindeg[node] == 0).collect();
    let mut visited = 0usize;
    while let Some(node) = stack.pop() {
        visited += 1;
        for &successor in &qsucc[node] {
            qindeg[successor] -= 1;
            if qindeg[successor] == 0 {
                stack.push(successor);
            }
        }
    }
    if visited != next {
        return topological_colour_runs(supported, float64, compile_class, succ, pred);
    }
    // Schedule existing convex regions as atomic units. Only shapeless regions
    // may coalesce across independent branches: shape-keyed and eager regions
    // retain their input boundaries and cache keys.
    let mut units = clusters.clone();
    units.extend(
        (0..n)
            .filter(|&node| !supported[node])
            .map(|node| vec![node]),
    );
    let eligible: Vec<_> = units
        .iter()
        .map(|unit| {
            unit.iter().all(|&node| {
                supported[node] && compile_class[node] == CompilePartitionClass::Shapeless
            })
        })
        .collect();
    let wide: Vec<_> = units.iter().map(|unit| float64[unit[0]]).collect();
    let classes = vec![CompilePartitionClass::Shapeless; next];
    let edges: Vec<Vec<_>> = qsucc
        .iter()
        .map(|edges| edges.iter().copied().collect())
        .collect();
    let mut parents = vec![Vec::new(); next];
    for (from, successors) in edges.iter().enumerate() {
        for &to in successors {
            parents[to].push(from);
        }
    }
    let mut runs: Vec<Vec<usize>> =
        topological_colour_runs(&eligible, &wide, &classes, &edges, &parents)
            .into_iter()
            .map(|run| {
                let mut nodes: Vec<_> = run
                    .into_iter()
                    .flat_map(|unit| units[unit].iter().copied())
                    .collect();
                nodes.sort_unstable();
                nodes
            })
            .collect();
    runs.extend(
        clusters
            .iter()
            .filter(|cluster| !eligible[qid[cluster[0]]])
            .cloned(),
    );
    if runs.len() < clusters.len() {
        runs.sort_by_key(|cluster| cluster[0]);
        return runs;
    }
    clusters.sort_by_key(|cluster| cluster[0]);
    clusters
}

/// Keep a ready colour running until its queue empties. Each run remains a
/// contiguous interval of a valid topological order, hence a convex region.
fn topological_colour_runs(
    supported: &[bool],
    float64: &[bool],
    compile_class: &[CompilePartitionClass],
    succ: &[Vec<usize>],
    pred: &[Vec<usize>],
) -> Vec<Vec<usize>> {
    const CLASSES: usize = 3;
    const UNSUPPORTED: usize = 2 * CLASSES;
    let colour = |node: usize| {
        if !supported[node] {
            return UNSUPPORTED;
        }
        usize::from(float64[node]) * CLASSES
            + match compile_class[node] {
                CompilePartitionClass::Shapeless => 0,
                CompilePartitionClass::ShapeKeyed => 1,
                CompilePartitionClass::Eager => 2,
            }
    };
    let mut ready: Vec<BinaryHeap<Reverse<usize>>> =
        (0..=UNSUPPORTED).map(|_| BinaryHeap::new()).collect();
    let mut indegree: Vec<_> = pred.iter().map(Vec::len).collect();
    for (node, &degree) in indegree.iter().enumerate() {
        if degree == 0 {
            ready[colour(node)].push(Reverse(node));
        }
    }
    let mut current: Option<usize> = None;
    let mut previous = None;
    let mut clusters: Vec<Vec<usize>> = Vec::new();
    loop {
        let next = current.filter(|&kind| !ready[kind].is_empty()).or_else(|| {
            ready
                .iter()
                .enumerate()
                .filter_map(|(kind, queue)| queue.peek().map(|node| (kind, node.0)))
                .min_by_key(|&(_, node)| node)
                .map(|(kind, _)| kind)
        });
        let Some(kind) = next else { break };
        let Reverse(node) = ready[kind].pop().unwrap();
        current = Some(kind);
        if supported[node] {
            if previous != Some(kind) {
                clusters.push(Vec::new());
            }
            clusters.last_mut().unwrap().push(node);
            previous = Some(kind);
        } else {
            previous = None;
        }
        for &successor in &succ[node] {
            indegree[successor] -= 1;
            if indegree[successor] == 0 {
                ready[colour(successor)].push(Reverse(successor));
            }
        }
    }
    clusters
}

fn uf_find(parent: &mut [usize], mut node: usize) -> usize {
    while parent[node] != node {
        parent[node] = parent[parent[node]];
        node = parent[node];
    }
    node
}

fn bit_set(bits: &mut [u64], index: usize) {
    bits[index >> 6] |= 1u64 << (index & 63);
}

fn bit_or_into(destination: &mut [u64], source: &[u64]) {
    for index in 0..destination.len() {
        destination[index] |= source[index];
    }
}

#[cfg(test)]
mod tests {
    use super::{
        build_contiguous_clusters, build_convex_clusters, cluster_edges, convex_bitsets,
        infer_boundary_indices, topological_colour_runs,
    };
    use crate::registry::CompilePartitionClass::{Eager, ShapeKeyed, Shapeless};
    use onnx_runtime_ir::{DataType, Graph, Node};

    fn region_graph(parents: &[&[usize]]) -> (Graph, Vec<onnx_runtime_ir::NodeId>) {
        let mut graph = Graph::new();
        let input = graph.create_named_value("input", DataType::Float32, Vec::new());
        let values: Vec<_> = (0..parents.len())
            .map(|i| graph.create_named_value(format!("v{i}"), DataType::Float32, Vec::new()))
            .collect();
        let mut nodes = Vec::new();
        for (i, parents) in parents.iter().enumerate() {
            let inputs = if parents.is_empty() {
                vec![Some(input)]
            } else {
                parents.iter().map(|&p| Some(values[p])).collect()
            };
            nodes.push(graph.insert_node(Node::new(
                onnx_runtime_ir::NodeId(0),
                "Compute",
                inputs,
                vec![values[i]],
            )));
        }
        (graph, nodes)
    }

    #[test]
    fn complete_q4_expert_body_is_one_supported_claim_across_capture_colours() {
        // Actual body topology: DQ/T/MM -> two gate/up Slices -> Min/Clip/Add
        // -> SwiGLU -> down MatMul, with its own DQ/T weight branch.
        let (mut graph, order) = region_graph(&[
            &[],
            &[0],
            &[1],
            &[2],
            &[2],
            &[3],
            &[4],
            &[6],
            &[5, 7],
            &[],
            &[9],
            &[8, 10],
        ]);
        for (&id, op) in order.iter().zip([
            "DequantizePacked",
            "Transpose",
            "MatMul",
            "Slice",
            "Slice",
            "Min",
            "Clip",
            "Add",
            "SwiGLU",
            "DequantizePacked",
            "Transpose",
            "MatMul",
        ]) {
            graph.node_mut(id).op_type = op.into();
        }
        let classes = [
            Eager, Eager, Eager, Shapeless, Shapeless, Shapeless, Shapeless, Shapeless, Shapeless,
            Eager, Eager, Eager,
        ];
        let regions = vec![order[0..3].to_vec(), order[9..12].to_vec()];
        let clusters = super::build_convex_clusters_with_regions(
            &graph,
            &order,
            &[true; 12],
            &[false; 12],
            &classes,
            &regions,
        );
        assert_eq!(
            clusters,
            vec![order.clone()],
            "GetCapability must not expose capture colours as host execution boundaries"
        );

        let mut supported = [true; 12];
        supported[7] = false;
        let declined = super::build_convex_clusters_with_regions(
            &graph,
            &order,
            &supported,
            &[false; 12],
            &classes,
            &regions,
        );
        assert!(declined.iter().all(|cluster| !cluster.contains(&order[7])));
        assert!(
            declined
                .iter()
                .all(|cluster| !(cluster.contains(&order[2]) && cluster.contains(&order[11]))),
            "an unsupported node on the path forbids a nonconvex whole-body claim"
        );

        let mut wide = [false; 12];
        wide[9..].fill(true);
        let typed = super::build_convex_clusters_with_regions(
            &graph,
            &order,
            &[true; 12],
            &wide,
            &classes,
            &regions,
        );
        assert!(typed.iter().all(|cluster| {
            cluster.iter().all(|node| {
                wide[order.iter().position(|id| id == node).unwrap()]
                    == wide[order.iter().position(|id| id == &cluster[0]).unwrap()]
            })
        }));
        assert!(
            typed
                .iter()
                .all(|cluster| !(cluster.contains(&order[8]) && cluster.contains(&order[11]))),
            "float64 CPU-stream boundaries remain real execution boundaries"
        );
    }

    #[test]
    fn mixed_capture_regions_do_not_absorb_unrelated_shapeless_or_eager_arms() {
        let (graph, order) = region_graph(&[&[], &[0], &[]]);
        for unrelated in [Shapeless, Eager] {
            let classes = [Shapeless, Eager, unrelated];
            let expected = vec![order[0..2].to_vec(), vec![order[2]]];
            assert_eq!(
                build_convex_clusters(&graph, &order, &[true; 3], &[false; 3], &classes),
                expected
            );
            assert_eq!(
                super::build_convex_clusters_with_regions(
                    &graph,
                    &order,
                    &[true; 3],
                    &[false; 3],
                    &classes,
                    &[order[0..2].to_vec()]
                ),
                expected
            );
        }
    }

    #[test]
    fn atomic_regions_keep_weight_prefixes_with_their_products() {
        let (graph, order) = region_graph(&[&[], &[], &[], &[0, 2], &[3], &[1, 4]]);
        let classes = vec![Eager, Eager, Shapeless, Eager, Shapeless, Eager];
        let regions = vec![vec![order[0], order[3]], vec![order[1], order[5]]];
        let clusters = super::build_convex_clusters_with_regions(
            &graph,
            &order,
            &[true; 6],
            &[false; 6],
            &classes,
            &regions,
        );
        for region in regions {
            assert!(
                clusters
                    .iter()
                    .any(|c| region.iter().all(|n| c.contains(n)))
            );
        }
        assert_eq!(clusters, vec![order]);
    }

    #[test]
    fn atomic_regions_join_capture_constraints_but_preserve_dtype_boundaries() {
        let (graph, order) = region_graph(&[&[], &[0]]);
        for (classes, wide, expected_regions) in [
            (vec![Eager, ShapeKeyed], vec![false, false], 1),
            (vec![Eager, Eager], vec![false, true], 2),
        ] {
            let clusters = super::build_convex_clusters_with_regions(
                &graph,
                &order,
                &[true; 2],
                &wide,
                &classes,
                std::slice::from_ref(&order),
            );
            assert_eq!(clusters.len(), expected_regions);
        }
    }

    #[test]
    fn nonconvex_atomic_region_is_declined() {
        let (graph, order) = region_graph(&[&[], &[0], &[1]]);
        let classes = vec![Eager, Shapeless, Eager];
        let clusters = super::build_convex_clusters_with_regions(
            &graph,
            &order,
            &[true, false, true],
            &[false; 3],
            &classes,
            &[vec![order[0], order[2]]],
        );
        assert_eq!(clusters, vec![vec![order[0]], vec![order[2]]]);
    }

    #[test]
    fn cyclic_atomic_quotient_uses_ordinary_convex_groups() {
        let (graph, order) = region_graph(&[&[], &[], &[0], &[1]]);
        let clusters = super::build_convex_clusters_with_regions(
            &graph,
            &order,
            &[true; 4],
            &[false; 4],
            &[Eager; 4],
            &[vec![order[0], order[3]], vec![order[1], order[2]]],
        );
        assert_eq!(
            clusters,
            vec![vec![order[0], order[2]], vec![order[1], order[3]]]
        );
    }

    #[test]
    fn convex_bitsets_match_path_definition_exhaustively() {
        const N: usize = 5;
        let edges = (0..N)
            .flat_map(|a| (a + 1..N).map(move |b| (a, b)))
            .collect::<Vec<_>>();
        for edge_mask in 0..1usize << edges.len() {
            let mut reach = [0u64; N];
            for (i, &(a, b)) in edges.iter().enumerate() {
                if edge_mask & (1 << i) != 0 {
                    reach[a] |= 1 << b;
                }
            }
            for k in (0..N).rev() {
                for a in 0..k {
                    if reach[a] & (1 << k) != 0 {
                        reach[a] |= reach[k];
                    }
                }
            }
            for members in 0..1u64 << N {
                let mut descendants = 0;
                let mut ancestors = 0;
                for (node, &reachable) in reach.iter().enumerate() {
                    if members & (1 << node) != 0 {
                        descendants |= reachable;
                    }
                    if reachable & members != 0 {
                        ancestors |= 1 << node;
                    }
                }
                let path_definition = reach.iter().enumerate().all(|(node, &reachable)| {
                    members & (1 << node) != 0
                        || descendants & (1 << node) == 0
                        || reachable & members == 0
                });
                assert_eq!(
                    convex_bitsets(&[members], &[descendants], &[ancestors]),
                    path_definition,
                    "edges={edge_mask}, members={members}"
                );
            }
        }
    }

    fn chain(n: usize) -> (Vec<Vec<usize>>, Vec<Vec<usize>>) {
        let mut succ = vec![Vec::new(); n];
        let mut pred = vec![Vec::new(); n];
        for index in 0..n.saturating_sub(1) {
            succ[index].push(index + 1);
            pred[index + 1].push(index);
        }
        (succ, pred)
    }

    #[test]
    fn convex_clustering_handles_long_decoder_chains() {
        let n = 10_000;
        let (succ, pred) = chain(n);
        assert_eq!(
            cluster_edges(
                &vec![true; n],
                &vec![false; n],
                &vec![Shapeless; n],
                &succ,
                &pred
            ),
            vec![(0..n).collect::<Vec<_>>()]
        );
    }

    #[test]
    fn convex_clustering_preserves_colours_and_contiguity() {
        let n = 8;
        let (succ, pred) = chain(n);
        let supported = vec![true; n];
        let float64 = vec![false, false, true, true, true, true, false, false];
        assert_eq!(
            cluster_edges(&supported, &float64, &vec![Shapeless; n], &succ, &pred),
            vec![vec![0, 1], vec![2, 3, 4, 5], vec![6, 7]]
        );
        let order = (0..n)
            .map(|index| onnx_runtime_ir::NodeId(index as u32))
            .collect::<Vec<_>>();
        assert_eq!(
            build_contiguous_clusters(&order, &supported, &float64, &vec![Shapeless; n]),
            vec![
                vec![onnx_runtime_ir::NodeId(0), onnx_runtime_ir::NodeId(1)],
                vec![
                    onnx_runtime_ir::NodeId(2),
                    onnx_runtime_ir::NodeId(3),
                    onnx_runtime_ir::NodeId(4),
                    onnx_runtime_ir::NodeId(5)
                ],
                vec![onnx_runtime_ir::NodeId(6), onnx_runtime_ir::NodeId(7)]
            ]
        );
    }

    #[test]
    fn ir_topology_matches_legacy_adjacency_clustering() {
        let mut graph = Graph::new();
        let input = graph.create_named_value("input", DataType::Float32, Vec::new());
        let values = (0..5)
            .map(|index| {
                graph.create_named_value(format!("value_{index}"), DataType::Float32, Vec::new())
            })
            .collect::<Vec<_>>();
        let mut previous = input;
        for output in &values {
            graph.insert_node(Node::new(
                onnx_runtime_ir::NodeId(0),
                "Identity",
                vec![Some(previous)],
                vec![*output],
            ));
            previous = *output;
        }
        let order = graph.topological_order().unwrap();
        let (successors, predecessors) = chain(order.len());
        let supported = vec![true; order.len()];
        let float64 = vec![false, true, true, false, false];
        let classes = vec![Shapeless; order.len()];
        let legacy = cluster_edges(&supported, &float64, &classes, &successors, &predecessors);
        let ir = build_convex_clusters(&graph, &order, &supported, &float64, &classes)
            .into_iter()
            .map(|cluster| {
                cluster
                    .into_iter()
                    .map(|node| {
                        order
                            .iter()
                            .position(|&candidate| candidate == node)
                            .unwrap()
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        assert_eq!(ir, legacy);
    }

    #[test]
    fn connected_support_is_not_split_by_capture_constraints() {
        let (succ, pred) = chain(5);
        assert_eq!(
            cluster_edges(
                &[true; 5],
                &[false; 5],
                &[Shapeless, ShapeKeyed, Eager, ShapeKeyed, Shapeless],
                &succ,
                &pred,
            ),
            vec![vec![0, 1, 2, 3, 4]]
        );
    }

    #[test]
    fn disconnected_compatible_nodes_share_one_acyclic_region() {
        let empty = vec![vec![]; 4];
        assert_eq!(
            cluster_edges(&[true; 4], &[false; 4], &[Shapeless; 4], &empty, &empty),
            vec![vec![0, 1, 2, 3]]
        );
    }

    #[test]
    fn regrouping_preserves_independent_shape_keyed_cache_boundaries() {
        let succ = vec![vec![2], vec![], vec![], vec![]];
        let pred = vec![vec![], vec![], vec![0], vec![]];
        assert_eq!(
            cluster_edges(
                &[true; 4],
                &[false; 4],
                &[ShapeKeyed, ShapeKeyed, ShapeKeyed, Shapeless],
                &succ,
                &pred,
            ),
            vec![vec![0, 2], vec![1], vec![3]],
        );
    }

    #[test]
    fn ready_colour_runs_group_independent_interleaved_branches() {
        let succ = vec![vec![2], vec![3], vec![4], vec![5], vec![], vec![]];
        let pred = vec![vec![], vec![], vec![0], vec![1], vec![2], vec![3]];
        assert_eq!(
            topological_colour_runs(
                &[true; 6],
                &[false; 6],
                &[Shapeless, Eager, Shapeless, Eager, Shapeless, Eager],
                &succ,
                &pred,
            ),
            vec![vec![0, 2, 4], vec![1, 3, 5]]
        );
        let (succ, pred) = chain(3);
        assert_eq!(
            topological_colour_runs(
                &[true, false, true],
                &[false; 3],
                &[Shapeless; 3],
                &succ,
                &pred
            ),
            vec![vec![0], vec![2]]
        );
    }

    #[test]
    fn interleaved_convex_groups_keep_every_supported_node() {
        // Both {0,3} and {1,2} are convex, but contracting both creates a cycle.
        let succ = vec![vec![2, 3], vec![2, 3], vec![], vec![]];
        let pred = vec![vec![], vec![], vec![0, 1], vec![0, 1]];
        let classes = [Shapeless, ShapeKeyed, ShapeKeyed, Shapeless];
        let groups = cluster_edges(&[true; 4], &[false; 4], &classes, &succ, &pred);
        let mut nodes = groups.iter().flatten().copied().collect::<Vec<_>>();
        nodes.sort_unstable();
        assert_eq!(nodes, vec![0, 1, 2, 3]);
        assert_ne!(groups, vec![vec![0, 3], vec![1, 2]]);
        assert_eq!(
            groups,
            vec![vec![0, 1, 2, 3]],
            "the complete supported convex graph has no cyclic quotient"
        );
    }

    #[test]
    fn branched_partitions_cover_supported_nodes_with_an_acyclic_quotient() {
        for seed in 1u64..=256 {
            let n = 7;
            let mut state = seed;
            let mut next_bit = || {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                state >> 63 != 0
            };
            let mut succ = vec![Vec::new(); n];
            let mut pred = vec![Vec::new(); n];
            for (from, successors) in succ.iter_mut().enumerate() {
                for (to, predecessors) in pred.iter_mut().enumerate().skip(from + 1) {
                    if next_bit() {
                        successors.push(to);
                        predecessors.push(from);
                    }
                }
            }
            let supported = (0..n)
                .map(|_| seed % 2 == 0 || next_bit())
                .collect::<Vec<_>>();
            let wide = (0..n)
                .map(|_| seed % 3 == 0 && next_bit())
                .collect::<Vec<_>>();
            let classes = (0..n)
                .map(|_| if next_bit() { ShapeKeyed } else { Shapeless })
                .collect::<Vec<_>>();
            for groups in [
                cluster_edges(&supported, &wide, &classes, &succ, &pred),
                topological_colour_runs(&supported, &wide, &classes, &succ, &pred),
            ] {
                let mut owner = vec![usize::MAX; n];
                for (id, group) in groups.iter().enumerate() {
                    for &node in group {
                        assert!(supported[node]);
                        assert_eq!(owner[node], usize::MAX);
                        assert_eq!(wide[node], wide[group[0]]);
                        // Capture classes may mix inside a supported execution region.
                        // Real CompileShapeSafety is retained by PlanBuilder.
                        owner[node] = id;
                    }
                }
                let mut count = groups.len();
                for (node, id) in owner.iter_mut().enumerate() {
                    assert_eq!(*id != usize::MAX, supported[node]);
                    if *id == usize::MAX {
                        *id = count;
                        count += 1;
                    }
                }
                let mut outgoing = vec![Vec::new(); count];
                let mut incoming = vec![0; count];
                for (node, successors) in succ.iter().enumerate() {
                    for &to in successors {
                        let (a, b) = (owner[node], owner[to]);
                        if a != b {
                            outgoing[a].push(b);
                            incoming[b] += 1;
                        }
                    }
                }
                let mut ready = (0..count)
                    .filter(|&id| incoming[id] == 0)
                    .collect::<Vec<_>>();
                let mut seen = 0;
                while let Some(id) = ready.pop() {
                    seen += 1;
                    for &to in &outgoing[id] {
                        incoming[to] -= 1;
                        if incoming[to] == 0 {
                            ready.push(to);
                        }
                    }
                }
                assert_eq!(seen, count, "cyclic quotient for seed {seed}");
            }
        }
    }

    #[test]
    fn uniformly_coloured_graphs_remain_maximal() {
        let (succ, pred) = chain(8);
        assert_eq!(
            cluster_edges(&[true; 8], &[false; 8], &[Shapeless; 8], &succ, &pred,),
            vec![(0..8).collect::<Vec<_>>()]
        );
        let succ = vec![vec![1, 2], vec![3], vec![3], vec![]];
        let pred = vec![vec![], vec![0], vec![0], vec![1, 2]];
        assert_eq!(
            cluster_edges(&[true; 4], &[true; 4], &[Shapeless; 4], &succ, &pred,),
            vec![vec![0, 1, 2, 3]]
        );
    }

    #[test]
    fn shape_keyed_capture_does_not_split_connected_execution_regions() {
        let (succ, pred) = chain(5);
        assert_eq!(
            cluster_edges(
                &[true; 5],
                &[false; 5],
                &[Shapeless, Shapeless, ShapeKeyed, Shapeless, Shapeless],
                &succ,
                &pred,
            ),
            vec![vec![0, 1, 2, 3, 4]]
        );
        let order = (0..5)
            .map(|index| onnx_runtime_ir::NodeId(index as u32))
            .collect::<Vec<_>>();
        assert_eq!(
            build_contiguous_clusters(
                &order,
                &[true; 5],
                &[false; 5],
                &[Shapeless, ShapeKeyed, ShapeKeyed, Shapeless, Shapeless],
            ),
            vec![order.clone()]
        );
        assert_eq!(
            build_contiguous_clusters(
                &order,
                &[true, true, false, true, true],
                &[false; 5],
                &[Shapeless, ShapeKeyed, Eager, ShapeKeyed, Shapeless]
            ),
            vec![order[0..2].to_vec(), order[3..5].to_vec()]
        );
    }

    #[test]
    fn structural_boundaries_use_the_last_residual_add() {
        let layers = 24;
        let mut op_types = Vec::new();
        let mut successors = Vec::new();
        let mut predecessors = Vec::new();
        let mut anchors = Vec::new();
        for _ in 0..layers {
            let anchor = op_types.len();
            anchors.push(anchor);
            op_types.extend(["GroupQueryAttention", "Add", "MatMul", "Add"].map(String::from));
            successors.extend([vec![], vec![], vec![], vec![]]);
            predecessors.extend([vec![], vec![], vec![], vec![]]);
        }
        for &anchor in anchors.iter().take(layers - 1) {
            let next = anchor + 4;
            for (from, to) in [
                (anchor, anchor + 1),
                (anchor + 1, anchor + 2),
                (anchor + 2, anchor + 3),
                (anchor + 3, next),
            ] {
                successors[from].push(to);
                predecessors[to].push(from);
            }
        }
        let boundaries =
            infer_boundary_indices(&op_types, &successors, &predecessors, &anchors).unwrap();
        assert_eq!(boundaries.len(), layers - 1);
        assert_eq!(boundaries[0], 3);
        assert_eq!(boundaries[layers - 2], (layers - 2) * 4 + 3);
    }
}

#[cfg(test)]
mod atomic_region_tests {
    use super::*;
    use onnx_runtime_ir::{DataType, Node, static_shape};

    fn graph(parents: &[&[usize]]) -> (Graph, Vec<NodeId>, Vec<ValueId>) {
        let mut graph = Graph::new();
        let input = graph.create_named_value("input", DataType::Float32, static_shape([1]));
        graph.add_input(input);
        let values: Vec<_> = (0..parents.len())
            .map(|i| {
                graph.create_named_value(format!("v{i}"), DataType::Float32, static_shape([1]))
            })
            .collect();
        let nodes = parents
            .iter()
            .enumerate()
            .map(|(i, parents)| {
                let inputs = if parents.is_empty() {
                    vec![Some(input)]
                } else {
                    parents.iter().map(|&p| Some(values[p])).collect()
                };
                graph.insert_node(Node::new(NodeId(0), "Compute", inputs, vec![values[i]]))
            })
            .collect();
        (graph, nodes, values)
    }
    fn region(nodes: &[NodeId], values: &[ValueId]) -> AtomicRegion {
        AtomicRegion {
            nodes: nodes.to_vec(),
            internal_values: values.to_vec(),
            certifiable: true,
        }
    }

    #[test]
    fn final_atomic_guard_rejects_split_and_disabled_regions_without_hiding_standalone_nodes() {
        let (graph, nodes, values) = graph(&[&[], &[0], &[1], &[]]);
        let regions = [region(&nodes[..3], &values[..2])];
        let complete = vec![nodes[..3].to_vec(), vec![nodes[3]]];
        assert!(broken_atomic_region_nodes(&graph, &complete, &regions, true).is_empty());
        let expected = nodes[..3].iter().copied().collect::<HashSet<_>>();
        let split = vec![nodes[..2].to_vec(), vec![nodes[2]], vec![nodes[3]]];
        assert_eq!(
            broken_atomic_region_nodes(&graph, &split, &regions, true),
            expected
        );
        assert_eq!(
            broken_atomic_region_nodes(&graph, &complete, &regions, false),
            expected
        );
        assert!(broken_atomic_region_nodes(&graph, &complete, &[], false).is_empty());
        let missing = vec![vec![nodes[0]], vec![nodes[3]]];
        assert_eq!(
            broken_atomic_region_nodes(&graph, &missing, &regions, true),
            expected
        );
    }

    #[test]
    fn final_atomic_guard_closes_over_shared_decodes_and_external_uses() {
        let (mut graph, nodes, values) = graph(&[&[], &[0], &[1], &[0], &[3], &[]]);
        let regions = [
            region(&[nodes[0], nodes[1], nodes[2]], &[values[0], values[1]]),
            region(&[nodes[0], nodes[3], nodes[4]], &[values[0], values[3]]),
        ];
        let complete = vec![nodes[..5].to_vec(), vec![nodes[5]]];
        assert!(broken_atomic_region_nodes(&graph, &complete, &regions, true).is_empty());
        let split = vec![
            nodes[..3].to_vec(),
            vec![nodes[3]],
            vec![nodes[4]],
            vec![nodes[5]],
        ];
        let expected = nodes[..5].iter().copied().collect::<HashSet<_>>();
        assert_eq!(
            broken_atomic_region_nodes(&graph, &split, &regions, true),
            expected
        );
        graph.add_output(values[0]);
        assert_eq!(
            broken_atomic_region_nodes(&graph, &complete, &regions, true),
            expected
        );
    }

    #[test]
    fn final_atomic_guard_declines_classifier_proved_capture_owners_together() {
        let (graph, nodes, values) = graph(&[&[], &[0], &[1], &[]]);
        // The facade with actual lexical/initializer metadata certifies scopes;
        // the partitioner must not infer captures from a payload-free IR whose
        // initializer map intentionally omits local backing owners.
        let region = AtomicRegion {
            nodes: nodes.clone(),
            internal_values: values[..2].to_vec(),
            certifiable: false,
        };
        let clusters = vec![nodes[..3].to_vec(), vec![nodes[3]]];
        assert_eq!(
            broken_atomic_region_nodes(&graph, &clusters, &[region], true),
            nodes.into_iter().collect::<HashSet<_>>()
        );
    }

    #[test]
    fn final_atomic_guard_declines_uncertifiable_views() {
        let (graph, nodes, values) = graph(&[&[], &[0], &[1]]);
        let mut region = region(&nodes, &values[..2]);
        region.certifiable = false;
        assert_eq!(
            broken_atomic_region_nodes(&graph, std::slice::from_ref(&nodes), &[region], true),
            nodes.into_iter().collect::<HashSet<_>>()
        );
    }

    #[test]
    fn disconnected_component_merge_positive_and_guard_cases() {
        // Build a graph with a large main chain (66 nodes) + a small disconnected chain (4 nodes).
        let make_disconnected_graph = |main_len: usize, small_len: usize, connect: bool| {
            let mut graph = Graph::new();
            let input_a = graph.create_named_value("input_a", DataType::Float32, static_shape([1]));
            let input_b = graph.create_named_value("input_b", DataType::Float32, static_shape([1]));
            graph.add_input(input_a);
            graph.add_input(input_b);
            let mut main_vals = Vec::with_capacity(main_len);
            let mut main_nodes = Vec::with_capacity(main_len);
            for i in 0..main_len {
                let v =
                    graph.create_named_value(format!("m{i}"), DataType::Float32, static_shape([1]));
                let src = if i == 0 { input_a } else { main_vals[i - 1] };
                let n =
                    graph.insert_node(Node::new(NodeId(0), "Compute", vec![Some(src)], vec![v]));
                main_vals.push(v);
                main_nodes.push(n);
            }
            let mut small_vals = Vec::with_capacity(small_len);
            let mut small_nodes = Vec::with_capacity(small_len);
            for i in 0..small_len {
                let v =
                    graph.create_named_value(format!("s{i}"), DataType::Float32, static_shape([1]));
                let src = if i == 0 {
                    if connect { main_vals[0] } else { input_b }
                } else {
                    small_vals[i - 1]
                };
                let n =
                    graph.insert_node(Node::new(NodeId(0), "Compute", vec![Some(src)], vec![v]));
                small_vals.push(v);
                small_nodes.push(n);
            }
            (graph, main_nodes, small_nodes)
        };

        // Positive case: large cluster (>64) with an Eager node + small isolated component (<=64)
        // merges into one partition in topological order.
        let (graph, main_nodes, small_nodes) = make_disconnected_graph(66, 4, false);
        let order: Vec<NodeId> = main_nodes.iter().chain(&small_nodes).copied().collect();
        let total = order.len();
        let mut modes = vec![CompilePartitionClass::Shapeless; total];
        modes[0] = CompilePartitionClass::Eager;
        let clusters = build_convex_clusters(
            &graph,
            &order,
            &vec![true; total],
            &vec![false; total],
            &modes,
        );
        assert_eq!(clusters.len(), 1);
        assert_eq!(clusters[0], order);

        // Positive via build_convex_clusters_with_regions too.
        let clusters_r = build_convex_clusters_with_regions(
            &graph,
            &order,
            &vec![true; total],
            &vec![false; total],
            &modes,
            &[],
        );
        assert_eq!(clusters_r.len(), 1);
        assert_eq!(clusters_r[0], order);

        // Guard 1: main cluster >64 without any Eager node stays separate from the small component
        // (use ShapeKeyed, since all-Shapeless branches intentionally coalesce later in cluster_edges).
        let shape_keyed_only = vec![CompilePartitionClass::ShapeKeyed; total];
        let clusters = build_convex_clusters(
            &graph,
            &order,
            &vec![true; total],
            &vec![false; total],
            &shape_keyed_only,
        );
        assert_eq!(clusters.len(), 2);

        // Guard 2: unsupported node present -> do not merge disconnected components.
        let mut supported = vec![true; total];
        supported[total - 1] = false;
        let clusters =
            build_convex_clusters(&graph, &order, &supported, &vec![false; total], &modes);
        assert_eq!(clusters.len(), 2);

        // Guard 3: mixed float64 cluster -> do not merge into float32 main cluster.
        let mut f64_flags = vec![false; total];
        for flag in f64_flags.iter_mut().skip(66) {
            *flag = true;
        }
        let clusters =
            build_convex_clusters(&graph, &order, &vec![true; total], &f64_flags, &modes);
        assert_eq!(clusters.len(), 2);

        // Guard 4: second disconnected component >64 nodes -> stays separate.
        let (big2_graph, m_nodes, s_nodes) = make_disconnected_graph(66, 65, false);
        let big2_order: Vec<NodeId> = m_nodes.iter().chain(&s_nodes).copied().collect();
        let big2_total = big2_order.len();
        let mut big2_modes = vec![CompilePartitionClass::Shapeless; big2_total];
        big2_modes[0] = CompilePartitionClass::Eager;
        let clusters = build_convex_clusters(
            &big2_graph,
            &big2_order,
            &vec![true; big2_total],
            &vec![false; big2_total],
            &big2_modes,
        );
        assert_eq!(clusters.len(), 2);

        // Guard 5: connected small component split by an unsupported barrier must NOT merge across
        // the unsupported node.
        let (conn_graph, m_nodes, s_nodes) = make_disconnected_graph(66, 4, true);
        let conn_order: Vec<NodeId> = m_nodes.iter().chain(&s_nodes).copied().collect();
        let conn_total = conn_order.len();
        let mut conn_modes = vec![CompilePartitionClass::Shapeless; conn_total];
        conn_modes[0] = CompilePartitionClass::Eager;
        let mut conn_supported = vec![true; conn_total];
        conn_supported[66] = false; // barrier between main[0] and small[1..4]
        let clusters = build_convex_clusters(
            &conn_graph,
            &conn_order,
            &conn_supported,
            &vec![false; conn_total],
            &conn_modes,
        );
        assert_eq!(clusters.len(), 2);
    }

    #[test]
    fn split_annotated_layer_clusters_keeps_trailing_tail_with_final_partition() {
        // Chain of `num_boundaries` layer-boundary nodes followed by `tail_nodes` post-layer ops
        // (e.g. final layer, RMSNorm, lm_head).
        let build_chain = |num_boundaries: usize, tail_nodes: usize| {
            let mut graph = Graph::new();
            let input = graph.create_named_value("input", DataType::Float32, static_shape([1]));
            graph.add_input(input);
            let mut prev = input;
            let mut nodes = Vec::with_capacity(num_boundaries + tail_nodes);
            let mut boundaries = HashSet::new();
            for i in 0..(num_boundaries + tail_nodes) {
                let v =
                    graph.create_named_value(format!("v{i}"), DataType::Float32, static_shape([1]));
                let n =
                    graph.insert_node(Node::new(NodeId(0), "Compute", vec![Some(prev)], vec![v]));
                if i < num_boundaries {
                    boundaries.insert(v);
                }
                nodes.push(n);
                prev = v;
            }
            (graph, nodes, boundaries)
        };

        // Exact multiple with trailing nodes: 4 boundaries, span 2, 2 tail nodes -> 2 partitions
        // (`[0..2]` and `[2..6]`), not an orphaned 3rd `[4..6]` partition.
        let (graph, nodes, boundaries) = build_chain(4, 2);
        let split = split_annotated_layer_clusters(&graph, vec![nodes.clone()], &boundaries, 2);
        assert_eq!(split, vec![nodes[0..2].to_vec(), nodes[2..6].to_vec()]);

        // Exact multiple without trailing nodes: 4 boundaries, span 2 -> 2 partitions.
        let (graph, nodes, boundaries) = build_chain(4, 0);
        let split = split_annotated_layer_clusters(&graph, vec![nodes.clone()], &boundaries, 2);
        assert_eq!(split, vec![nodes[0..2].to_vec(), nodes[2..4].to_vec()]);

        // Non-multiple with trailing nodes: 5 boundaries, span 2, 2 tail nodes -> 3 partitions.
        let (graph, nodes, boundaries) = build_chain(5, 2);
        let split = split_annotated_layer_clusters(&graph, vec![nodes.clone()], &boundaries, 2);
        assert_eq!(
            split,
            vec![
                nodes[0..2].to_vec(),
                nodes[2..4].to_vec(),
                nodes[4..7].to_vec(),
            ]
        );
    }
}
