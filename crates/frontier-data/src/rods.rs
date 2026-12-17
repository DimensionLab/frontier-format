// SPDX-License-Identifier: Apache-2.0
//! Rods (VTK line and poly-line cells: cables, wires, sutures, guidewires) drawn as tubes.
//!
//! A surface renderer draws triangles only, so a line cell would be invisible. [`Tubes`]
//! chains the segments of a mesh into polylines once and turns the centreline positions
//! of any time step into a ring of `sides` vertices per centreline vertex, oriented with
//! parallel-transport frames (no twist along a smooth rod). Each tube vertex keeps the
//! centreline vertex it came from ([`Tubes::source`]), so per-vertex fields colour the
//! tube with the rod's own values.
//!
//! Tubes are open (no end caps); the renderer lights both sides of a triangle.

use std::collections::HashMap;

pub use crate::mesh::{VTK_LINE, VTK_POLY_LINE};
/// Ring vertices per centreline vertex: 8 keeps a 2 mm cable round at screen sizes and
/// costs 8 vertices per rod vertex.
pub const DEFAULT_SIDES: usize = 8;

#[derive(Debug, Clone, PartialEq)]
pub struct Tubes {
    /// Centreline vertex indices of every polyline (at least two each).
    chains: Vec<Vec<u32>>,
    sides: usize,
    radius: f32,
    /// Centreline vertex behind every tube vertex, in tube vertex order.
    source: Vec<u32>,
    /// Radius per mesh point (branching vessel trees taper); `radius` where absent or not
    /// positive.
    radii: Option<Vec<f32>>,
}

/// The segments of the line and poly-line cells of a padded cell array.
pub fn line_segments(cells: &[i32], nodes_per_cell: usize, cell_types: &[i32]) -> Vec<[u32; 2]> {
    let mut out = Vec::new();
    if nodes_per_cell == 0 {
        return out;
    }
    for (c, &ty) in cell_types.iter().enumerate() {
        if ty != VTK_LINE && ty != VTK_POLY_LINE {
            continue;
        }
        let Some(row) = cells.get(c * nodes_per_cell..(c + 1) * nodes_per_cell) else {
            break;
        };
        let nodes: Vec<u32> = row
            .iter()
            .take_while(|&&i| i >= 0)
            .map(|&i| i as u32)
            .collect();
        for w in nodes.windows(2) {
            if w[0] != w[1] {
                out.push([w[0], w[1]]);
            }
        }
    }
    out
}

/// Order segments into vertex chains: a chain runs between vertices whose degree is not 2
/// (ends and junctions); closed loops become chains that start and end at the same vertex.
pub fn chains(segments: &[[u32; 2]]) -> Vec<Vec<u32>> {
    let mut adj: HashMap<u32, Vec<(u32, usize)>> = HashMap::new();
    for (k, s) in segments.iter().enumerate() {
        adj.entry(s[0]).or_default().push((s[1], k));
        adj.entry(s[1]).or_default().push((s[0], k));
    }
    let mut used = vec![false; segments.len()];
    let mut out = Vec::new();
    let walk = |start: u32, first: (u32, usize), used: &mut Vec<bool>| -> Vec<u32> {
        let mut chain = vec![start];
        let (mut cur, mut seg) = first;
        loop {
            used[seg] = true;
            chain.push(cur);
            let nb = &adj[&cur];
            if nb.len() != 2 {
                break;
            }
            match nb.iter().find(|(_, s)| !used[*s]) {
                Some(&(next, s)) => {
                    cur = next;
                    seg = s;
                }
                None => break,
            }
        }
        chain
    };
    let mut ends: Vec<u32> = adj
        .iter()
        .filter(|(_, nb)| nb.len() != 2)
        .map(|(v, _)| *v)
        .collect();
    ends.sort_unstable();
    for v in ends {
        for &(next, s) in &adj[&v].clone() {
            if !used[s] {
                out.push(walk(v, (next, s), &mut used));
            }
        }
    }
    // What is left are closed loops.
    for k in 0..segments.len() {
        if !used[k] {
            let [a, b] = segments[k];
            out.push(walk(a, (b, k), &mut used));
        }
    }
    out
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn norm(a: [f32; 3]) -> Option<[f32; 3]> {
    let l = dot(a, a).sqrt();
    (l > 1e-20 && l.is_finite()).then(|| [a[0] / l, a[1] / l, a[2] / l])
}

/// A unit vector perpendicular to `t`.
fn any_normal(t: [f32; 3]) -> [f32; 3] {
    let helper = if t[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    norm(cross(t, helper)).unwrap_or([0.0, 0.0, 1.0])
}

impl Tubes {
    /// Tubes of `radius` (metres, or the store's length unit) around the rods of a padded
    /// cell array; `None` when the mesh has no line cells.
    pub fn from_cells(
        cells: &[i32],
        nodes_per_cell: usize,
        cell_types: &[i32],
        radius: f32,
        sides: usize,
    ) -> Option<Self> {
        Self::from_segments(
            &line_segments(cells, nodes_per_cell, cell_types),
            radius,
            sides,
        )
    }

    pub fn from_segments(segments: &[[u32; 2]], radius: f32, sides: usize) -> Option<Self> {
        if segments.is_empty() {
            return None;
        }
        let sides = sides.max(3);
        let chains: Vec<Vec<u32>> = chains(segments)
            .into_iter()
            .filter(|c| c.len() >= 2)
            .collect();
        let source = chains
            .iter()
            .flat_map(|c| c.iter().flat_map(move |&v| std::iter::repeat_n(v, sides)))
            .collect();
        Some(Self {
            chains,
            sides,
            radius,
            source,
            radii: None,
        })
    }

    /// Per-point radii (indexed by mesh point), for tubes that taper.
    pub fn with_radii(mut self, radii: Vec<f32>) -> Self {
        self.radii = Some(radii);
        self
    }

    fn radius_at(&self, v: u32) -> f32 {
        self.radii
            .as_ref()
            .and_then(|r| r.get(v as usize))
            .copied()
            .filter(|r| r.is_finite() && *r > 0.0)
            .unwrap_or(self.radius)
    }

    pub fn radius(&self) -> f32 {
        self.radius
    }

    pub fn sides(&self) -> usize {
        self.sides
    }

    pub fn n_chains(&self) -> usize {
        self.chains.len()
    }

    pub fn n_vertices(&self) -> usize {
        self.source.len()
    }

    /// Centreline vertex of every tube vertex.
    pub fn source(&self) -> &[u32] {
        &self.source
    }

    /// Triangles of the tubes with tube vertex 0 at index `base`.
    pub fn indices(&self, base: u32) -> Vec<u32> {
        let s = self.sides as u32;
        let mut out = Vec::new();
        let mut ring0 = base;
        for c in &self.chains {
            for i in 0..c.len() as u32 - 1 {
                let a = ring0 + i * s;
                let b = a + s;
                for k in 0..s {
                    let k1 = (k + 1) % s;
                    out.extend_from_slice(&[a + k, b + k, b + k1, a + k, b + k1, a + k1]);
                }
            }
            ring0 += c.len() as u32 * s;
        }
        out
    }

    /// Tube vertex positions (`xyz` per vertex) from the centreline `points` (`xyz` per
    /// mesh point). Rings follow parallel-transport frames, so a straight rod does not twist
    /// and a curved one turns its rings smoothly.
    pub fn positions(&self, points: &[f32]) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.source.len() * 3);
        let at = |v: u32| -> [f32; 3] {
            let i = v as usize * 3;
            match points.get(i..i + 3) {
                Some(p) => [p[0], p[1], p[2]],
                None => [0.0; 3],
            }
        };
        let angles: Vec<(f32, f32)> = (0..self.sides)
            .map(|k| {
                let a = std::f32::consts::TAU * k as f32 / self.sides as f32;
                (a.cos(), a.sin())
            })
            .collect();
        for c in &self.chains {
            let pts: Vec<[f32; 3]> = c.iter().map(|&v| at(v)).collect();
            let radii: Vec<f32> = c.iter().map(|&v| self.radius_at(v)).collect();
            let n = pts.len();
            let mut normal: Option<[f32; 3]> = None;
            for i in 0..n {
                let ahead = pts[(i + 1).min(n - 1)];
                let behind = pts[i.saturating_sub(1)];
                let t = norm(sub(ahead, behind))
                    .or_else(|| norm(sub(pts[n - 1], pts[0])))
                    .unwrap_or([0.0, 0.0, 1.0]);
                // Parallel transport: remove the new tangent from the previous normal.
                let nrm = match normal {
                    Some(prev) => {
                        let d = dot(prev, t);
                        norm([prev[0] - d * t[0], prev[1] - d * t[1], prev[2] - d * t[2]])
                            .unwrap_or_else(|| any_normal(t))
                    }
                    None => any_normal(t),
                };
                normal = Some(nrm);
                let bin = cross(t, nrm);
                let p = pts[i];
                let r = radii[i];
                for &(ca, sa) in &angles {
                    for k in 0..3 {
                        out.push(p[k] + r * (ca * nrm[k] + sa * bin[k]));
                    }
                }
            }
        }
        out
    }

    /// `values` (one per mesh point) at the tube vertices.
    pub fn gather(&self, values: &[f32]) -> Vec<f32> {
        self.source
            .iter()
            .map(|&v| values.get(v as usize).copied().unwrap_or(f32::NAN))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn line_cells_become_segments_and_chains() {
        // a triangle (ignored), a 3-segment line split over cells, and a poly-line
        let cells = [0, 1, 2, -1, 3, 4, -1, -1, 4, 5, -1, -1, 6, 7, 8, -1];
        let types = [5, VTK_LINE, VTK_LINE, VTK_POLY_LINE];
        let segs = line_segments(&cells, 4, &types);
        assert_eq!(segs, vec![[3, 4], [4, 5], [6, 7], [7, 8]]);
        let mut ch = chains(&segs);
        ch.sort();
        assert_eq!(ch, vec![vec![3, 4, 5], vec![6, 7, 8]]);
    }

    #[test]
    fn a_closed_loop_is_one_chain() {
        let segs = [[0, 1], [1, 2], [2, 0]];
        let ch = chains(&segs);
        assert_eq!(ch.len(), 1);
        assert_eq!(ch[0].len(), 4);
        assert_eq!(ch[0].first(), ch[0].last());
    }

    #[test]
    fn rings_sit_at_the_radius_around_the_centreline() {
        let pts = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.5, 0.0];
        let t = Tubes::from_segments(&[[0, 1], [1, 2]], 0.01, 8).unwrap();
        assert_eq!(t.n_vertices(), 24);
        let p = t.positions(&pts);
        assert_eq!(p.len(), 72);
        for (k, &v) in t.source().iter().enumerate() {
            let c = &pts[v as usize * 3..v as usize * 3 + 3];
            let d = ((p[k * 3] - c[0]).powi(2)
                + (p[k * 3 + 1] - c[1]).powi(2)
                + (p[k * 3 + 2] - c[2]).powi(2))
            .sqrt();
            assert!((d - 0.01).abs() < 1e-5, "vertex {k} at {d}");
        }
        // first ring is perpendicular to the first segment (x axis)
        for k in 0..8 {
            assert!(p[k * 3].abs() < 1e-6);
        }
        let idx = t.indices(100);
        assert_eq!(idx.len(), 2 * 8 * 6);
        assert!(idx.iter().all(|&i| (100..124).contains(&i)));
        assert_eq!(t.gather(&[1.0, 2.0, 3.0])[8], 2.0);
    }

    #[test]
    fn a_straight_rod_does_not_twist() {
        let pts: Vec<f32> = (0..5).flat_map(|i| [0.0, 0.0, i as f32]).collect();
        let segs: Vec<[u32; 2]> = (0..4).map(|i| [i, i + 1]).collect();
        let t = Tubes::from_segments(&segs, 0.1, 6).unwrap();
        let p = t.positions(&pts);
        for ring in 1..5 {
            for k in 0..6 {
                let (a, b) = (k * 3, (ring * 6 + k) * 3);
                assert!((p[a] - p[b]).abs() < 1e-6 && (p[a + 1] - p[b + 1]).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn per_point_radii_taper_the_tube() {
        let t = Tubes::from_segments(&[[0, 1]], 0.1, 4)
            .unwrap()
            .with_radii(vec![0.2, 0.05]);
        let p = t.positions(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
        let r = |v: usize| (p[3 * v + 1].powi(2) + p[3 * v + 2].powi(2)).sqrt();
        assert!((r(0) - 0.2).abs() < 1e-6 && (r(4) - 0.05).abs() < 1e-6);
        // Points without a positive radius keep the tube radius.
        let t = Tubes::from_segments(&[[0, 1]], 0.1, 4)
            .unwrap()
            .with_radii(vec![0.0]);
        let p = t.positions(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
        assert!(
            (r(0) - 0.1).abs() < 1e-6 || ((p[1].powi(2) + p[2].powi(2)).sqrt() - 0.1).abs() < 1e-6
        );
    }

    #[test]
    fn no_line_cells_no_tubes() {
        assert!(Tubes::from_cells(&[0, 1, 2], 3, &[5], 0.1, 8).is_none());
    }
}
