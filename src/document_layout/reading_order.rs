//! Dual-relation reading-order decoding, based on PaddleX's PP-DocLayoutV4 reference.
//! https://github.com/PaddlePaddle/PaddleX/blob/develop/paddlex/inference/models/layout_analysis/utils.py
use std::collections::BTreeMap;

fn find_cycle(edges: &[Vec<Option<f32>>]) -> Option<Vec<usize>> {
    fn visit(
        v: usize,
        edges: &[Vec<Option<f32>>],
        state: &mut [u8],
        path: &mut Vec<usize>,
    ) -> Option<Vec<usize>> {
        state[v] = 1;
        path.push(v);
        for (u, edge) in edges[v].iter().enumerate() {
            if edge.is_none() {
                continue;
            }
            if state[u] == 0 {
                if let Some(cycle) = visit(u, edges, state, path) {
                    return Some(cycle);
                }
            } else if state[u] == 1 {
                let i = path.iter().position(|&x| x == u).unwrap();
                return Some(path[i..].to_vec());
            }
        }
        path.pop();
        state[v] = 2;
        None
    }
    let mut state = vec![0; edges.len()];
    for i in 0..edges.len() {
        if state[i] == 0 {
            if let Some(cycle) = visit(i, edges, &mut state, &mut Vec::new()) {
                return Some(cycle);
            }
        }
    }
    None
}
fn root(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}
fn sigmoid(x: f32) -> f64 {
    let t = (-f64::from(x).abs()).exp();
    if x >= 0.0 {
        1.0 / (1.0 + t)
    } else {
        t / (1.0 + t)
    }
}

pub fn decode(
    query_ids: &[usize],
    relative: &[f32],
    successor: &[f32],
    query_count: usize,
) -> Vec<usize> {
    if query_ids.len() <= 1 {
        return vec![0; query_ids.len()];
    }
    let mut unique = query_ids.to_vec();
    unique.sort_unstable();
    unique.dedup();
    let n = unique.len();
    let mut edges = vec![vec![None; n]; n];
    let mut scores = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..n {
            if i == j {
                continue;
            }
            let idx = unique[i] * query_count + unique[j];
            let s = successor[idx];
            if s > 0.0 {
                edges[i][j] = Some(s);
            }
            scores[i][j] = sigmoid(relative[idx]);
        }
    }
    while let Some(cycle) = find_cycle(&edges) {
        let mut weakest = None;
        let mut minimum = f32::INFINITY;
        for i in 0..cycle.len() {
            let (a, b) = (cycle[i], cycle[(i + 1) % cycle.len()]);
            let strength = edges[a][b].unwrap();
            if strength < minimum {
                minimum = strength;
                weakest = Some((a, b));
            }
        }
        if let Some((a, b)) = weakest {
            edges[a][b] = None;
        } else {
            break;
        }
    }
    let mut parent: Vec<_> = (0..n).collect();
    let mut in_degree = vec![0; n];
    for i in 0..n {
        for j in 0..n {
            if edges[i][j].is_some() {
                let (a, b) = (root(&mut parent, i), root(&mut parent, j));
                if a != b {
                    parent[a] = b;
                }
                in_degree[j] += 1;
            }
        }
    }
    let mut component_index = BTreeMap::new();
    let mut components: Vec<Vec<usize>> = Vec::new();
    for i in 0..n {
        let r = root(&mut parent, i);
        let c = *component_index.entry(r).or_insert_with(|| {
            components.push(Vec::new());
            components.len() - 1
        });
        components[c].push(i);
    }
    let votes: Vec<f64> = (0..n).map(|j| (0..n).map(|i| scores[i][j]).sum()).collect();
    let mut ranked = Vec::new();
    for comp in components {
        let mean = comp.iter().map(|&i| votes[i]).sum::<f64>() / comp.len() as f64;
        let mut available: Vec<usize> = comp
            .iter()
            .copied()
            .filter(|&i| in_degree[i] == 0)
            .collect();
        let mut sequence = Vec::new();
        while !available.is_empty() {
            let best = *available
                .iter()
                .max_by(|&&a, &&b| {
                    let sa: f64 = available
                        .iter()
                        .filter(|&&x| x != a)
                        .map(|&x| scores[a][x])
                        .sum();
                    let sb: f64 = available
                        .iter()
                        .filter(|&&x| x != b)
                        .map(|&x| scores[b][x])
                        .sum();
                    sa.total_cmp(&sb).then_with(|| b.cmp(&a))
                })
                .unwrap();
            available.retain(|&i| i != best);
            sequence.push(best);
            for j in 0..n {
                if edges[best][j].is_some() {
                    in_degree[j] -= 1;
                    if in_degree[j] == 0 {
                        available.push(j);
                    }
                }
            }
        }
        ranked.push((mean, sequence));
    }
    ranked.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut pos = vec![0; n];
    for (rank, node) in ranked
        .into_iter()
        .flat_map(|(_, sequence)| sequence)
        .enumerate()
    {
        pos[node] = rank;
    }
    query_ids
        .iter()
        .map(|q| pos[unique.binary_search(q).unwrap()])
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn breaks_weak_cycle_and_orders_duplicate_queries() {
        let relative = [0., 5., 5., -5., 0., 5., -5., -5., 0.];
        let successor = [0., 5., 0., 0., 0., 5., 1., 0., 0.];
        assert_eq!(
            decode(&[2, 0, 1, 1], &relative, &successor, 3),
            vec![2, 0, 1, 1]
        );
    }
}
