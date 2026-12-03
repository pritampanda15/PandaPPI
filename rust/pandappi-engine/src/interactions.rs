//! High-performance multi-core spatial-hash PPI interaction detection,
//! contact deduplication, occupancy aggregation, ML fingerprinting, and
//! snapshot selection for PandaPPI.
//!
//! Supports protein-protein, protein-peptide, antibody-antigen, and
//! DNA/RNA-protein complexes in GROMACS XTC trajectories and multi-MODEL PDBs.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::thread;

use crate::geometry::{angle_between_vectors_deg, angle_deg, centroid, ring_normal, Vec3};
use crate::spatial_hash::SpatialGrid;
use crate::topology::{write_snapshot_pdb, PreparedSystem};
use crate::xtc::RawXtcFrame;

pub const HBOND_CUTOFF: f64 = 3.5;
pub const DISULFIDE_CUTOFF: f64 = 2.2;
pub const WATER_BRIDGE_CUTOFF: f64 = 3.5;
pub const WATER_ANGLE_MIN: f64 = 71.0;
pub const WATER_ANGLE_MAX: f64 = 140.0;
pub const METAL_CUTOFF: f64 = 3.0;
pub const RING_ANGLE_CUTOFF: f64 = 30.0;
pub const HALOGEN_ANGLE_MIN: f64 = 150.0;
pub const VDW_FACTOR: f64 = 1.4;

pub const NUM_KINDS: usize = 14;

pub const INTERACTION_TYPES: [&str; NUM_KINDS] = [
    "hydrogen_bonds",
    "salt_bridges",
    "hydrophobic",
    "pi_stacking",
    "cation_pi",
    "ch_pi",
    "disulfide",
    "sulfur_aromatic",
    "water_mediated",
    "metal_coordination",
    "halogen_bonds",
    "amide_aromatic",
    "amide_amide",
    "van_der_waals",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(usize)]
pub enum InteractionKind {
    HydrogenBonds = 0,
    SaltBridges = 1,
    Hydrophobic = 2,
    PiStacking = 3,
    CationPi = 4,
    ChPi = 5,
    Disulfide = 6,
    SulfurAromatic = 7,
    WaterMediated = 8,
    MetalCoordination = 9,
    HalogenBonds = 10,
    AmideAromatic = 11,
    AmideAmide = 12,
    VanDerWaals = 13,
}

impl InteractionKind {
    pub const ALL: [InteractionKind; NUM_KINDS] = [
        Self::HydrogenBonds,
        Self::SaltBridges,
        Self::Hydrophobic,
        Self::PiStacking,
        Self::CationPi,
        Self::ChPi,
        Self::Disulfide,
        Self::SulfurAromatic,
        Self::WaterMediated,
        Self::MetalCoordination,
        Self::HalogenBonds,
        Self::AmideAromatic,
        Self::AmideAmide,
        Self::VanDerWaals,
    ];

    #[inline]
    pub fn as_str(self) -> &'static str {
        INTERACTION_TYPES[self as usize]
    }
}

#[derive(Debug, Clone)]
pub struct DetectConfig {
    pub distance_cutoff: f64,
    pub hbond_cutoff: f64,
    pub include_intrachain: bool,
    pub include_vdw: bool,
    pub water_angle_check: bool,
    pub threads: usize,
}

impl Default for DetectConfig {
    fn default() -> Self {
        Self {
            distance_cutoff: 4.5,
            hbond_cutoff: HBOND_CUTOFF,
            include_intrachain: false,
            include_vdw: false,
            water_angle_check: false,
            threads: 0, // 0 => auto-detect available parallelism
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ContactKey {
    pub res1: usize,
    pub res2: usize,
    pub kind: InteractionKind,
}

#[derive(Debug, Clone)]
pub struct ContactFeature {
    pub res1: usize,
    pub res2: usize,
    pub kind: InteractionKind,
    pub dist: f64,
    pub atom1: usize,
    pub atom2: usize,
}

#[derive(Debug, Clone)]
pub struct FrameAnalysis {
    pub frame_idx: usize,
    pub step: i32,
    pub time_ps: f32,
    /// Per-interaction-type deduplicated contact counts (atom/group level)
    pub counts: [usize; NUM_KINDS],
    /// Total specific (non-vdW) contacts
    pub n_specific: usize,
    /// Total contacts including vdW (if enabled)
    pub n_interactions: usize,
    /// Number of active chain-pair interfaces in this frame
    pub n_interfaces: usize,
    /// Number of unique residues making at least one contact in this frame
    pub n_residues: usize,
    /// Per-(chain_pair_idx) specific contact counts for timeline plotting
    pub pair_counts: BTreeMap<(usize, usize), usize>,
    /// Deduplicated per-(res1, res2, kind) closest contact features
    pub features: Vec<ContactFeature>,
}

#[inline]
fn pos_of(coords: &[[f32; 3]], idx: usize) -> Vec3 {
    let c = coords[idx];
    Vec3::new(c[0] as f64, c[1] as f64, c[2] as f64)
}

#[inline]
fn vdw_radius(el: &str) -> Option<f64> {
    match el {
        "H" => Some(1.20),
        "C" => Some(1.70),
        "N" => Some(1.55),
        "O" => Some(1.52),
        "P" => Some(1.80),
        "S" => Some(1.80),
        "F" => Some(1.47),
        "CL" => Some(1.75),
        "BR" => Some(1.85),
        "I" => Some(1.98),
        _ => None,
    }
}

/// Canonical ordered residue pair `(r_lo, r_hi, a_lo, a_hi)` so every physical
/// contact is indexed consistently across frames regardless of detection order.
#[inline]
fn canon_pair(
    sys: &PreparedSystem,
    r1: usize,
    a1: usize,
    r2: usize,
    a2: usize,
) -> (usize, usize, usize, usize) {
    let c1 = &sys.residues[r1].chain;
    let c2 = &sys.residues[r2].chain;
    if (c1, r1) <= (c2, r2) {
        (r1, r2, a1, a2)
    } else {
        (r2, r1, a2, a1)
    }
}

#[inline]
fn chain_pair_key(sys: &PreparedSystem, r1: usize, r2: usize) -> (usize, usize) {
    let c1 = sys.residues[r1].chain_idx;
    let c2 = sys.residues[r2].chain_idx;
    if sys.chains[c1].id <= sys.chains[c2].id {
        (c1, c2)
    } else {
        (c2, c1)
    }
}

/// Analyze a single frame using 3D spatial hashing for O(N) inter-chain interaction detection.
pub fn analyze_frame(
    sys: &PreparedSystem,
    coords: &[[f32; 3]],
    frame_idx: usize,
    step: i32,
    time_ps: f32,
    cfg: &DetectConfig,
) -> FrameAnalysis {
    let dc = cfg.distance_cutoff;
    let dc_sq = dc * dc;
    let hb_cut = cfg.hbond_cutoff;
    let hb_sq = hb_cut * hb_cut;

    let mut counts = [0usize; NUM_KINDS];
    // Per-(res1, res2, kind) -> (min_dist, atom1, atom2)
    let mut best_features: HashMap<ContactKey, (f64, usize, usize)> = HashMap::new();
    // Exact atom-level deduplication for accurate contact counts matching PandaPPI reports
    let mut seen_contacts: HashSet<(InteractionKind, usize, usize)> = HashSet::new();
    let mut pair_counts: BTreeMap<(usize, usize), usize> = BTreeMap::new();

    let mut record = |kind: InteractionKind,
                      r1: usize,
                      a1: usize,
                      r2: usize,
                      a2: usize,
                      dist: f64| {
        let (ra, rb, aa, ab) = canon_pair(sys, r1, a1, r2, a2);
        let dedup_a = aa.min(ab);
        let dedup_b = aa.max(ab);
        if !seen_contacts.insert((kind, dedup_a, dedup_b)) {
            return;
        }
        counts[kind as usize] += 1;
        if kind != InteractionKind::VanDerWaals {
            let cp = chain_pair_key(sys, ra, rb);
            *pair_counts.entry(cp).or_insert(0) += 1;
        }
        let key = ContactKey {
            res1: ra,
            res2: rb,
            kind,
        };
        best_features
            .entry(key)
            .and_modify(|e| {
                if dist < e.0 {
                    *e = (dist, aa, ab);
                }
            })
            .or_insert((dist, aa, ab));
    };

    // -------------------------------------------------------------------------
    // 1. Hydrogen bonds & Water-mediated bridges (SpatialGrid on polar atoms)
    // -------------------------------------------------------------------------
    let polar_cell = hb_cut.max(WATER_BRIDGE_CUTOFF).max(3.5);
    let mut polar_grid =
        SpatialGrid::with_capacity(polar_cell, sys.polar_atom_indices.len() / 2 + 16);
    for &aidx in &sys.polar_atom_indices {
        polar_grid.insert(aidx, pos_of(coords, aidx));
    }

    // 1a. Direct hydrogen bonds (unordered atom pairs across chains)
    for &a1 in &sys.polar_atom_indices {
        let r1 = match sys.atom_to_res[a1] {
            Some(r) => r,
            None => continue,
        };
        let c1 = sys.residues[r1].chain_idx;
        let p1 = pos_of(coords, a1);
        polar_grid.query_radius(p1, hb_cut, |a2| {
            if a2 <= a1 {
                return;
            }
            let r2 = match sys.atom_to_res[a2] {
                Some(r) => r,
                None => return,
            };
            let c2 = sys.residues[r2].chain_idx;
            if c1 == c2 && !cfg.include_intrachain {
                return;
            }
            if r1 == r2 {
                return;
            }
            let d2 = p1.dist_sq(pos_of(coords, a2));
            if d2 <= hb_sq {
                record(InteractionKind::HydrogenBonds, r1, a1, r2, a2, d2.sqrt());
            }
        });
    }

    // 1b. Water-mediated bridges (O(N_waters) with spatial hash + AABB reject!)
    if !sys.water_o_indices.is_empty() && !sys.polar_atom_indices.is_empty() {
        let mut min_x = f64::INFINITY;
        let mut min_y = f64::INFINITY;
        let mut min_z = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        let mut max_z = f64::NEG_INFINITY;
        for &aidx in &sys.polar_atom_indices {
            let p = pos_of(coords, aidx);
            min_x = min_x.min(p.x);
            min_y = min_y.min(p.y);
            min_z = min_z.min(p.z);
            max_x = max_x.max(p.x);
            max_y = max_y.max(p.y);
            max_z = max_z.max(p.z);
        }
        let wb_cut = WATER_BRIDGE_CUTOFF;
        let wb_sq = wb_cut * wb_cut;
        let mut hits: Vec<(usize, usize, f64, Vec3)> = Vec::with_capacity(8);

        for &widx in &sys.water_o_indices {
            let wp = pos_of(coords, widx);
            if wp.x < min_x - wb_cut
                || wp.x > max_x + wb_cut
                || wp.y < min_y - wb_cut
                || wp.y > max_y + wb_cut
                || wp.z < min_z - wb_cut
                || wp.z > max_z + wb_cut
            {
                continue;
            }
            hits.clear();
            polar_grid.query_radius(wp, wb_cut, |aidx| {
                let p = pos_of(coords, aidx);
                let d2 = wp.dist_sq(p);
                if d2 <= wb_sq {
                    if let Some(ridx) = sys.atom_to_res[aidx] {
                        hits.push((ridx, aidx, d2.sqrt(), p));
                    }
                }
            });
            if hits.len() >= 2 {
                for i in 0..hits.len() {
                    for j in (i + 1)..hits.len() {
                        let (r1, a1, d1, p1) = hits[i];
                        let (r2, a2, d2, p2) = hits[j];
                        if r1 == r2 {
                            continue;
                        }
                        if sys.residues[r1].chain_idx == sys.residues[r2].chain_idx
                            && !cfg.include_intrachain
                        {
                            continue;
                        }
                        if cfg.water_angle_check {
                            if let Some(ang) = angle_deg(p1, wp, p2) {
                                if !(WATER_ANGLE_MIN..=WATER_ANGLE_MAX).contains(&ang) {
                                    continue;
                                }
                            } else {
                                continue;
                            }
                        }
                        record(
                            InteractionKind::WaterMediated,
                            r1,
                            a1,
                            r2,
                            a2,
                            0.5 * (d1 + d2),
                        );
                    }
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // 2. Salt bridges / Ionic interactions (proteins + DNA/RNA phosphates)
    // -------------------------------------------------------------------------
    {
        let mut neg_grid = SpatialGrid::with_capacity(dc.max(4.5), 64);
        let mut has_neg = false;
        for res in &sys.residues {
            for &aidx in &res.neg_charged_indices {
                neg_grid.insert(aidx, pos_of(coords, aidx));
                has_neg = true;
            }
        }
        if has_neg {
            for res in &sys.residues {
                for &pa in &res.pos_charged_indices {
                    let pp = pos_of(coords, pa);
                    neg_grid.query_radius(pp, dc, |na| {
                        let r2 = match sys.atom_to_res[na] {
                            Some(r) => r,
                            None => return,
                        };
                        if res.chain_idx == sys.residues[r2].chain_idx && !cfg.include_intrachain {
                            return;
                        }
                        if res.res_idx == r2 {
                            return;
                        }
                        let d2 = pp.dist_sq(pos_of(coords, na));
                        if d2 <= dc_sq {
                            record(InteractionKind::SaltBridges, res.res_idx, pa, r2, na, d2.sqrt());
                        }
                    });
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // 3. Hydrophobic interactions (closest C-C per hydrophobic residue pair)
    // -------------------------------------------------------------------------
    {
        let mut h_grid = SpatialGrid::with_capacity(dc.max(4.5), 256);
        let mut h_carbons: Vec<usize> = Vec::new();
        for res in &sys.residues {
            if res.is_hydrophobic {
                for &cidx in &res.carbon_atom_indices {
                    h_grid.insert(cidx, pos_of(coords, cidx));
                    h_carbons.push(cidx);
                }
            }
        }
        let mut best_pair: HashMap<(usize, usize), (f64, usize, usize)> = HashMap::new();
        for &c1 in &h_carbons {
            let r1 = sys.atom_to_res[c1].unwrap();
            let ch1 = sys.residues[r1].chain_idx;
            let p1 = pos_of(coords, c1);
            h_grid.query_radius(p1, dc, |c2| {
                let r2 = sys.atom_to_res[c2].unwrap();
                if r2 <= r1 {
                    return;
                }
                if ch1 == sys.residues[r2].chain_idx && !cfg.include_intrachain {
                    return;
                }
                let d2 = p1.dist_sq(pos_of(coords, c2));
                if d2 <= dc_sq {
                    let d = d2.sqrt();
                    best_pair
                        .entry((r1, r2))
                        .and_modify(|e| {
                            if d < e.0 {
                                *e = (d, c1, c2);
                            }
                        })
                        .or_insert((d, c1, c2));
                }
            });
        }
        for ((r1, r2), (d, c1, c2)) in best_pair {
            record(InteractionKind::Hydrophobic, r1, c1, r2, c2, d);
        }
    }

    // -------------------------------------------------------------------------
    // 4. Aromatic ring geometry (shared across pi-stacking, cation-pi, CH-pi,
    //    sulfur-aromatic, and amide-aromatic!)
    // -------------------------------------------------------------------------
    struct ComputedRing {
        res_idx: usize,
        chain_idx: usize,
        rep_atom: usize,
        center: Vec3,
        normal: Vec3,
    }
    let mut rings: Vec<ComputedRing> = Vec::new();
    let mut ring_pts: Vec<Vec3> = Vec::with_capacity(8);
    for res in &sys.residues {
        for rdef in &res.rings {
            ring_pts.clear();
            for &ai in &rdef.atom_indices {
                ring_pts.push(pos_of(coords, ai));
            }
            let ctr = centroid(&ring_pts);
            let norm = ring_normal(&ring_pts);
            rings.push(ComputedRing {
                res_idx: res.res_idx,
                chain_idx: res.chain_idx,
                rep_atom: rdef.atom_indices[0],
                center: ctr,
                normal: norm,
            });
        }
    }

    if !rings.is_empty() {
        let mut ring_grid = SpatialGrid::with_capacity(dc.max(5.0), rings.len() + 8);
        for (ri, r) in rings.iter().enumerate() {
            ring_grid.insert(ri, r.center);
        }

        // 4a. Pi-pi stacking (parallel, antiparallel, T-shaped)
        for (i, r1) in rings.iter().enumerate() {
            ring_grid.query_radius(r1.center, dc, |j| {
                if j <= i {
                    return;
                }
                let r2 = &rings[j];
                if r1.res_idx == r2.res_idx {
                    return;
                }
                if r1.chain_idx == r2.chain_idx && !cfg.include_intrachain {
                    return;
                }
                let d2 = r1.center.dist_sq(r2.center);
                if d2 <= dc_sq {
                    if let Some(ang) = angle_between_vectors_deg(r1.normal, r2.normal) {
                        let is_parallel = ang <= RING_ANGLE_CUTOFF || ang >= (180.0 - RING_ANGLE_CUTOFF);
                        let is_t = (90.0 - RING_ANGLE_CUTOFF..=90.0 + RING_ANGLE_CUTOFF).contains(&ang);
                        if is_parallel || is_t {
                            record(
                                InteractionKind::PiStacking,
                                r1.res_idx,
                                r1.rep_atom,
                                r2.res_idx,
                                r2.rep_atom,
                                d2.sqrt(),
                            );
                        }
                    }
                }
            });
        }

        // 4b. Cation-pi (ARG/LYS/HIS positive atoms -> protein or DNA/RNA aromatic rings)
        for res in &sys.residues {
            for &ca in &res.pos_charged_indices {
                let cp = pos_of(coords, ca);
                ring_grid.query_radius(cp, dc, |ri| {
                    let ring = &rings[ri];
                    if res.res_idx == ring.res_idx {
                        return;
                    }
                    if res.chain_idx == ring.chain_idx && !cfg.include_intrachain {
                        return;
                    }
                    let d2 = cp.dist_sq(ring.center);
                    if d2 <= dc_sq {
                        record(
                            InteractionKind::CationPi,
                            res.res_idx,
                            ca,
                            ring.res_idx,
                            ring.rep_atom,
                            d2.sqrt(),
                        );
                    }
                });
            }
        }

        // 4c. CH-pi (CH carbons -> aromatic ring center with ring-normal angle check)
        for res in &sys.residues {
            if !res.is_ch_donor {
                continue;
            }
            for &ca in &res.carbon_atom_indices {
                let cp = pos_of(coords, ca);
                ring_grid.query_radius(cp, dc, |ri| {
                    let ring = &rings[ri];
                    if res.res_idx == ring.res_idx {
                        return;
                    }
                    if res.chain_idx == ring.chain_idx && !cfg.include_intrachain {
                        return;
                    }
                    let d2 = cp.dist_sq(ring.center);
                    if d2 <= dc_sq && d2 > 1e-12 {
                        let vec = cp.sub(ring.center);
                        if let Some(ang) = angle_between_vectors_deg(vec, ring.normal) {
                            if ang <= RING_ANGLE_CUTOFF || ang >= (180.0 - RING_ANGLE_CUTOFF) {
                                record(
                                    InteractionKind::ChPi,
                                    res.res_idx,
                                    ca,
                                    ring.res_idx,
                                    ring.rep_atom,
                                    d2.sqrt(),
                                );
                            }
                        }
                    }
                });
            }
        }

        // 4d. Sulfur-aromatic (CYS SG / MET SD -> aromatic ring center)
        for res in &sys.residues {
            for opt_s in [res.cys_sg, res.met_sd] {
                if let Some(sa) = opt_s {
                    let sp = pos_of(coords, sa);
                    ring_grid.query_radius(sp, dc, |ri| {
                        let ring = &rings[ri];
                        if res.res_idx == ring.res_idx {
                            return;
                        }
                        if res.chain_idx == ring.chain_idx && !cfg.include_intrachain {
                            return;
                        }
                        let d2 = sp.dist_sq(ring.center);
                        if d2 <= dc_sq {
                            record(
                                InteractionKind::SulfurAromatic,
                                res.res_idx,
                                sa,
                                ring.res_idx,
                                ring.rep_atom,
                                d2.sqrt(),
                            );
                        }
                    });
                }
            }
        }

        // 4e. Amide-aromatic (amide centroid -> aromatic ring center)
        let mut am_pts: Vec<Vec3> = Vec::with_capacity(4);
        for res in &sys.residues {
            for am in &res.amides {
                am_pts.clear();
                for &ai in &am.atom_indices {
                    am_pts.push(pos_of(coords, ai));
                }
                let actr = centroid(&am_pts);
                ring_grid.query_radius(actr, dc, |ri| {
                    let ring = &rings[ri];
                    if res.res_idx == ring.res_idx {
                        return;
                    }
                    if res.chain_idx == ring.chain_idx && !cfg.include_intrachain {
                        return;
                    }
                    let d2 = actr.dist_sq(ring.center);
                    if d2 <= dc_sq {
                        record(
                            InteractionKind::AmideAromatic,
                            res.res_idx,
                            am.donor_idx,
                            ring.res_idx,
                            ring.rep_atom,
                            d2.sqrt(),
                        );
                    }
                });
            }
        }
    }

    // -------------------------------------------------------------------------
    // 5. Disulfide bridges (CYS SG-SG <= 2.2 A)
    // -------------------------------------------------------------------------
    {
        let mut sg_list: Vec<(usize, usize)> = Vec::new();
        for res in &sys.residues {
            if let Some(sg) = res.cys_sg {
                sg_list.push((res.res_idx, sg));
            }
        }
        let ss_sq = DISULFIDE_CUTOFF * DISULFIDE_CUTOFF;
        for i in 0..sg_list.len() {
            let (r1, a1) = sg_list[i];
            let p1 = pos_of(coords, a1);
            for &(r2, a2) in &sg_list[(i + 1)..] {
                if sys.residues[r1].chain_idx == sys.residues[r2].chain_idx
                    && !cfg.include_intrachain
                {
                    continue;
                }
                let d2 = p1.dist_sq(pos_of(coords, a2));
                if d2 <= ss_sq {
                    record(InteractionKind::Disulfide, r1, a1, r2, a2, d2.sqrt());
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // 6. Metal coordination bridges across chains (<= 3.0 A)
    // -------------------------------------------------------------------------
    if !sys.metal_indices.is_empty() && !sys.coord_atom_indices.is_empty() {
        let mut coord_grid =
            SpatialGrid::with_capacity(METAL_CUTOFF.max(3.0), sys.coord_atom_indices.len() / 2 + 8);
        for &aidx in &sys.coord_atom_indices {
            coord_grid.insert(aidx, pos_of(coords, aidx));
        }
        let m_sq = METAL_CUTOFF * METAL_CUTOFF;
        let mut hits: Vec<(usize, usize, f64)> = Vec::with_capacity(8);
        for &midx in &sys.metal_indices {
            let mp = pos_of(coords, midx);
            hits.clear();
            coord_grid.query_radius(mp, METAL_CUTOFF, |aidx| {
                let d2 = mp.dist_sq(pos_of(coords, aidx));
                if d2 <= m_sq {
                    if let Some(ridx) = sys.atom_to_res[aidx] {
                        hits.push((ridx, aidx, d2.sqrt()));
                    }
                }
            });
            if hits.len() >= 2 {
                for i in 0..hits.len() {
                    for j in (i + 1)..hits.len() {
                        let (r1, a1, d1) = hits[i];
                        let (r2, a2, d2) = hits[j];
                        if r1 == r2 {
                            continue;
                        }
                        if sys.residues[r1].chain_idx == sys.residues[r2].chain_idx
                            && !cfg.include_intrachain
                        {
                            continue;
                        }
                        record(
                            InteractionKind::MetalCoordination,
                            r1,
                            a1,
                            r2,
                            a2,
                            0.5 * (d1 + d2),
                        );
                    }
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // 7. Halogen bonds (C-X...Y, d <= distance_cutoff, angle >= 150 deg)
    // -------------------------------------------------------------------------
    for res in &sys.residues {
        for &(x_idx, c_idx) in &res.halogens {
            let xp = pos_of(coords, x_idx);
            let cp = pos_of(coords, c_idx);
            let v1 = xp.sub(cp);
            polar_grid.query_radius(xp, dc, |acc| {
                let r2 = match sys.atom_to_res[acc] {
                    Some(r) => r,
                    None => return,
                };
                if res.res_idx == r2 {
                    return;
                }
                if res.chain_idx == sys.residues[r2].chain_idx && !cfg.include_intrachain {
                    return;
                }
                let ap = pos_of(coords, acc);
                let d2 = xp.dist_sq(ap);
                if d2 <= dc_sq {
                    let v2 = ap.sub(xp);
                    if let Some(ang) = angle_between_vectors_deg(v1, v2) {
                        if ang >= HALOGEN_ANGLE_MIN {
                            record(
                                InteractionKind::HalogenBonds,
                                res.res_idx,
                                x_idx,
                                r2,
                                acc,
                                d2.sqrt(),
                            );
                        }
                    }
                }
            });
        }
    }

    // -------------------------------------------------------------------------
    // 8. Amide-amide hydrogen bonds (amide N -> amide O <= distance_cutoff)
    // -------------------------------------------------------------------------
    {
        let mut acc_grid = SpatialGrid::with_capacity(dc.max(4.5), sys.residues.len() + 16);
        let mut has_acc = false;
        for res in &sys.residues {
            for am in &res.amides {
                acc_grid.insert(am.acceptor_idx, pos_of(coords, am.acceptor_idx));
                has_acc = true;
            }
        }
        if has_acc {
            for res in &sys.residues {
                for am in &res.amides {
                    let dp = pos_of(coords, am.donor_idx);
                    acc_grid.query_radius(dp, dc, |acc| {
                        let r2 = match sys.atom_to_res[acc] {
                            Some(r) => r,
                            None => return,
                        };
                        if res.res_idx == r2 {
                            return;
                        }
                        if res.chain_idx == sys.residues[r2].chain_idx && !cfg.include_intrachain {
                            return;
                        }
                        let d2 = dp.dist_sq(pos_of(coords, acc));
                        if d2 <= dc_sq {
                            record(
                                InteractionKind::AmideAmide,
                                res.res_idx,
                                am.donor_idx,
                                r2,
                                acc,
                                d2.sqrt(),
                            );
                        }
                    });
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // 9. Optional Van der Waals contacts (spatial hash, off by default for MD)
    // -------------------------------------------------------------------------
    if cfg.include_vdw {
        let max_vdw = 2.0 * 1.98 * VDW_FACTOR; // ~5.54 A
        let mut all_grid =
            SpatialGrid::with_capacity(max_vdw, sys.macromol_atom_indices.len() / 2 + 16);
        for &aidx in &sys.macromol_atom_indices {
            if vdw_radius(&sys.atoms[aidx].element).is_some() {
                all_grid.insert(aidx, pos_of(coords, aidx));
            }
        }
        for &a1 in &sys.macromol_atom_indices {
            let rv1 = match vdw_radius(&sys.atoms[a1].element) {
                Some(r) => r,
                None => continue,
            };
            let r1 = sys.atom_to_res[a1].unwrap();
            let c1 = sys.residues[r1].chain_idx;
            let p1 = pos_of(coords, a1);
            let qrad = (rv1 + 1.98) * VDW_FACTOR;
            all_grid.query_radius(p1, qrad, |a2| {
                if a2 <= a1 {
                    return;
                }
                let r2 = sys.atom_to_res[a2].unwrap();
                if r1 == r2 {
                    return;
                }
                if c1 == sys.residues[r2].chain_idx && !cfg.include_intrachain {
                    return;
                }
                if let Some(rv2) = vdw_radius(&sys.atoms[a2].element) {
                    let cut = (rv1 + rv2) * VDW_FACTOR;
                    let d2 = p1.dist_sq(pos_of(coords, a2));
                    if d2 <= cut * cut {
                        record(InteractionKind::VanDerWaals, r1, a1, r2, a2, d2.sqrt());
                    }
                }
            });
        }
    }

    let mut active_res: HashSet<usize> = HashSet::new();
    let mut features: Vec<ContactFeature> = Vec::with_capacity(best_features.len());
    for (k, (dist, atom1, atom2)) in best_features {
        if k.kind != InteractionKind::VanDerWaals {
            active_res.insert(k.res1);
            active_res.insert(k.res2);
        }
        features.push(ContactFeature {
            res1: k.res1,
            res2: k.res2,
            kind: k.kind,
            dist,
            atom1,
            atom2,
        });
    }
    features.sort_by(|a, b| {
        (a.res1, a.res2, a.kind).cmp(&(b.res1, b.res2, b.kind))
    });

    let n_vdw = counts[InteractionKind::VanDerWaals as usize];
    let n_interactions: usize = counts.iter().sum();
    let n_specific = n_interactions - n_vdw;

    FrameAnalysis {
        frame_idx,
        step,
        time_ps,
        counts,
        n_specific,
        n_interactions,
        n_interfaces: pair_counts.len(),
        n_residues: active_res.len(),
        pair_counts,
        features,
    }
}

fn effective_threads(requested: usize, n_items: usize) -> usize {
    let avail = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let t = if requested == 0 { avail } else { requested };
    t.max(1).min(n_items.max(1))
}

/// Decompress and analyze a batch of raw XTC frames in parallel across CPU cores.
pub fn analyze_xtc_batch_parallel(
    sys: &PreparedSystem,
    raw_frames: &[RawXtcFrame],
    cfg: &DetectConfig,
) -> io::Result<Vec<FrameAnalysis>> {
    if raw_frames.is_empty() {
        return Ok(Vec::new());
    }
    let n_threads = effective_threads(cfg.threads, raw_frames.len());
    if n_threads == 1 || raw_frames.len() < 4 {
        let mut out = Vec::with_capacity(raw_frames.len());
        for rf in raw_frames {
            let dec = rf.decode()?;
            out.push(analyze_frame(
                sys,
                &dec.coords_angstrom,
                dec.frame_idx,
                dec.step,
                dec.time_ps,
                cfg,
            ));
        }
        return Ok(out);
    }

    let chunk_size = raw_frames.len().div_ceil(n_threads);
    let mut results: Vec<io::Result<Vec<FrameAnalysis>>> = Vec::new();
    thread::scope(|s| {
        let mut handles = Vec::new();
        for chunk in raw_frames.chunks(chunk_size) {
            handles.push(s.spawn(move || -> io::Result<Vec<FrameAnalysis>> {
                let mut local = Vec::with_capacity(chunk.len());
                for rf in chunk {
                    let dec = rf.decode()?;
                    local.push(analyze_frame(
                        sys,
                        &dec.coords_angstrom,
                        dec.frame_idx,
                        dec.step,
                        dec.time_ps,
                        cfg,
                    ));
                }
                Ok(local)
            }));
        }
        for h in handles {
            results.push(h.join().expect("worker thread panicked"));
        }
    });

    let mut out = Vec::with_capacity(raw_frames.len());
    for part in results {
        out.extend(part?);
    }
    Ok(out)
}

/// Analyze multi-MODEL PDB coordinate arrays in parallel.
pub fn analyze_models_parallel(
    sys: &PreparedSystem,
    models: &[Vec<[f32; 3]>],
    dt_ps: f32,
    cfg: &DetectConfig,
) -> Vec<FrameAnalysis> {
    if models.is_empty() {
        return Vec::new();
    }
    let n_threads = effective_threads(cfg.threads, models.len());
    if n_threads == 1 || models.len() < 4 {
        return models
            .iter()
            .enumerate()
            .map(|(i, coords)| analyze_frame(sys, coords, i, i as i32, i as f32 * dt_ps, cfg))
            .collect();
    }

    let chunk_size = models.len().div_ceil(n_threads);
    let mut parts: Vec<Vec<FrameAnalysis>> = Vec::new();
    thread::scope(|s| {
        let mut handles = Vec::new();
        for (ci, chunk) in models.chunks(chunk_size).enumerate() {
            let base = ci * chunk_size;
            handles.push(s.spawn(move || {
                chunk
                    .iter()
                    .enumerate()
                    .map(|(off, coords)| {
                        let idx = base + off;
                        analyze_frame(sys, coords, idx, idx as i32, idx as f32 * dt_ps, cfg)
                    })
                    .collect::<Vec<_>>()
            }));
        }
        for h in handles {
            parts.push(h.join().expect("worker thread panicked"));
        }
    });

    let mut out = Vec::with_capacity(models.len());
    for p in parts {
        out.extend(p);
    }
    out
}

#[derive(Debug, Clone)]
pub struct SnapshotSpec {
    pub every_ps: Option<f64>,
    pub stride: Option<usize>,
    pub start_ps: Option<f64>,
    pub end_ps: Option<f64>,
    pub water_shell_a: f64,
}

#[derive(Debug, Clone)]
pub struct ExportedSnapshot {
    pub frame_idx: usize,
    pub step: i32,
    pub time_ps: f32,
    pub label: String,
    pub pdb_path: PathBuf,
    pub n_specific: usize,
    pub n_interactions: usize,
}

/// Choose which frame indices to export as snapshots given time interval or stride.
pub fn select_snapshot_indices(frames: &[FrameAnalysis], spec: &SnapshotSpec) -> Vec<usize> {
    if frames.is_empty() {
        return Vec::new();
    }
    let in_window: Vec<usize> = frames
        .iter()
        .enumerate()
        .filter(|(_, f)| {
            let t = f.time_ps as f64;
            spec.start_ps.map_or(true, |s| t >= s - 1e-3)
                && spec.end_ps.map_or(true, |e| t <= e + 1e-3)
        })
        .map(|(i, _)| i)
        .collect();
    if in_window.is_empty() {
        return Vec::new();
    }

    if let Some(every_ps) = spec.every_ps {
        if every_ps > 0.0 {
            let t0 = frames[in_window[0]].time_ps as f64;
            let t_end = frames[*in_window.last().unwrap()].time_ps as f64;
            if (t_end - t0).abs() < 1e-6 {
                return vec![in_window[0]];
            }
            let mut chosen = Vec::new();
            let mut seen = HashSet::new();
            let mut target = spec.start_ps.unwrap_or(t0);
            if target < t0 {
                target = t0;
            }
            let mut cursor = 0usize;
            while target <= t_end + 1e-3 {
                while cursor + 1 < in_window.len()
                    && (frames[in_window[cursor + 1]].time_ps as f64 - target).abs()
                        <= (frames[in_window[cursor]].time_ps as f64 - target).abs()
                {
                    cursor += 1;
                }
                let best_i = in_window[cursor];
                if (frames[best_i].time_ps as f64 - target).abs() <= every_ps * 0.55
                    && seen.insert(best_i)
                {
                    chosen.push(best_i);
                }
                target += every_ps;
            }
            return chosen;
        }
    }

    let stride = spec.stride.unwrap_or(1).max(1);
    in_window.into_iter().step_by(stride).collect()
}

pub fn format_time_label(time_ps: f32, frame_idx: usize, use_time: bool) -> String {
    if !use_time {
        return format!("frame_{:05}", frame_idx);
    }
    let ns = time_ps as f64 / 1000.0;
    if (ns - ns.round()).abs() < 1e-3 {
        format!("t_{:05}ns", ns.round() as i64)
    } else if ((ns * 10.0) - (ns * 10.0).round()).abs() < 1e-3 {
        format!("t_{:06.1}ns", ns)
    } else {
        format!("t_{:07.0}ps", time_ps.round())
    }
}

/// Export selected snapshot PDBs into `<out_dir>/snapshots/<label>/<label>.pdb`.
pub fn export_snapshot_pdbs(
    out_dir: &Path,
    sys: &PreparedSystem,
    selected: &[(usize, &FrameAnalysis, Vec<[f32; 3]>)],
    water_shell_a: f64,
    use_time_labels: bool,
) -> io::Result<Vec<ExportedSnapshot>> {
    let snap_root = out_dir.join("snapshots");
    if !selected.is_empty() {
        fs::create_dir_all(&snap_root)?;
    }
    let mut exported = Vec::with_capacity(selected.len());
    for &(_idx, fa, ref coords) in selected {
        let label = format_time_label(fa.time_ps, fa.frame_idx, use_time_labels);
        let dir = snap_root.join(&label);
        fs::create_dir_all(&dir)?;
        let pdb_path = dir.join(format!("{}.pdb", label));
        write_snapshot_pdb(sys, coords, &pdb_path, water_shell_a, fa.time_ps)?;
        exported.push(ExportedSnapshot {
            frame_idx: fa.frame_idx,
            step: fa.step,
            time_ps: fa.time_ps,
            label,
            pdb_path,
            n_specific: fa.n_specific,
            n_interactions: fa.n_interactions,
        });
    }
    Ok(exported)
}

fn res_label(sys: &PreparedSystem, ridx: usize) -> String {
    let r = &sys.residues[ridx];
    format!("{}:{}{}", r.chain, r.canon_resname, r.resnum)
}

fn pair_label(sys: &PreparedSystem, c1: usize, c2: usize) -> String {
    format!("{}-{}", sys.chains[c1].id, sys.chains[c2].id)
}

/// Write summary CSV, interface occupancy CSV, residue occupancy CSV,
/// contact occupancy CSV, ML fingerprints CSV, and engine_manifest.json.
pub fn write_analysis_outputs(
    out_dir: &Path,
    sys: &PreparedSystem,
    frames: &[FrameAnalysis],
    snapshots: &[ExportedSnapshot],
    elapsed_sec: f64,
    write_fingerprints: bool,
) -> io::Result<()> {
    fs::create_dir_all(out_dir)?;
    let total_f = frames.len().max(1) as f64;

    // Collect all active chain-pair interfaces across the trajectory
    let mut all_pairs: BTreeSet<(usize, usize)> = BTreeSet::new();
    for f in frames {
        for &cp in f.pair_counts.keys() {
            all_pairs.insert(cp);
        }
    }
    let active_pairs: Vec<(usize, usize)> = all_pairs.into_iter().collect();

    // 1. trajectory_summary.csv
    let summary_path = out_dir.join("trajectory_summary.csv");
    {
        let mut w = BufWriter::new(File::create(&summary_path)?);
        write!(
            w,
            "frame_idx,step,time_ps,time_ns,n_specific,n_interactions,n_interfaces,n_residues"
        )?;
        for t in INTERACTION_TYPES {
            write!(w, ",{}", t)?;
        }
        for &(c1, c2) in &active_pairs {
            write!(w, ",pair_{}", pair_label(sys, c1, c2))?;
        }
        writeln!(w)?;
        for f in frames {
            write!(
                w,
                "{},{},{:.3},{:.6},{},{},{},{}",
                f.frame_idx,
                f.step,
                f.time_ps,
                f.time_ps as f64 / 1000.0,
                f.n_specific,
                f.n_interactions,
                f.n_interfaces,
                f.n_residues
            )?;
            for c in f.counts {
                write!(w, ",{}", c)?;
            }
            for &cp in &active_pairs {
                write!(w, ",{}", f.pair_counts.get(&cp).copied().unwrap_or(0))?;
            }
            writeln!(w)?;
        }
        w.flush()?;
    }

    // 2. Aggregate per-interface, per-residue, and per-contact-pair occupancies
    struct InterfaceAgg {
        n_frames: usize,
        total_contacts: usize,
        max_contacts: usize,
        type_frames: [usize; NUM_KINDS],
    }
    let mut iface_aggs: BTreeMap<(usize, usize), InterfaceAgg> = BTreeMap::new();

    let mut res_frame_count: BTreeMap<usize, usize> = BTreeMap::new();
    let mut res_dist_sum: BTreeMap<usize, f64> = BTreeMap::new();
    let mut res_type_counts: BTreeMap<usize, [usize; NUM_KINDS]> = BTreeMap::new();

    struct ContactAgg {
        n_frames: usize,
        dist_sum: f64,
        atom1_counts: HashMap<usize, usize>,
        atom2_counts: HashMap<usize, usize>,
    }
    let mut contact_aggs: BTreeMap<ContactKey, ContactAgg> = BTreeMap::new();
    let mut active_features: BTreeSet<ContactKey> = BTreeSet::new();

    for f in frames {
        // Per-frame interface contact totals
        for (&cp, &cnt) in &f.pair_counts {
            let agg = iface_aggs.entry(cp).or_insert(InterfaceAgg {
                n_frames: 0,
                total_contacts: 0,
                max_contacts: 0,
                type_frames: [0; NUM_KINDS],
            });
            agg.n_frames += 1;
            agg.total_contacts += cnt;
            if cnt > agg.max_contacts {
                agg.max_contacts = cnt;
            }
        }

        let mut frame_res_min: HashMap<usize, f64> = HashMap::new();
        let mut frame_res_types: HashMap<usize, [bool; NUM_KINDS]> = HashMap::new();
        let mut frame_iface_types: HashMap<(usize, usize), [bool; NUM_KINDS]> = HashMap::new();

        for feat in &f.features {
            if feat.kind == InteractionKind::VanDerWaals {
                continue;
            }
            let key = ContactKey {
                res1: feat.res1,
                res2: feat.res2,
                kind: feat.kind,
            };
            active_features.insert(key);

            let cagg = contact_aggs.entry(key).or_insert_with(|| ContactAgg {
                n_frames: 0,
                dist_sum: 0.0,
                atom1_counts: HashMap::new(),
                atom2_counts: HashMap::new(),
            });
            cagg.n_frames += 1;
            cagg.dist_sum += feat.dist;
            *cagg.atom1_counts.entry(feat.atom1).or_insert(0) += 1;
            *cagg.atom2_counts.entry(feat.atom2).or_insert(0) += 1;

            let cp = chain_pair_key(sys, feat.res1, feat.res2);
            frame_iface_types.entry(cp).or_insert([false; NUM_KINDS])[feat.kind as usize] = true;

            for r in [feat.res1, feat.res2] {
                frame_res_min
                    .entry(r)
                    .and_modify(|d| {
                        if feat.dist < *d {
                            *d = feat.dist;
                        }
                    })
                    .or_insert(feat.dist);
                frame_res_types.entry(r).or_insert([false; NUM_KINDS])[feat.kind as usize] = true;
            }
        }

        for (cp, flags) in frame_iface_types {
            if let Some(agg) = iface_aggs.get_mut(&cp) {
                for (k, &on) in flags.iter().enumerate() {
                    if on {
                        agg.type_frames[k] += 1;
                    }
                }
            }
        }
        for (r, min_d) in frame_res_min {
            *res_frame_count.entry(r).or_insert(0) += 1;
            *res_dist_sum.entry(r).or_insert(0.0) += min_d;
        }
        for (r, flags) in frame_res_types {
            let tc = res_type_counts.entry(r).or_insert([0; NUM_KINDS]);
            for (k, &on) in flags.iter().enumerate() {
                if on {
                    tc[k] += 1;
                }
            }
        }
    }

    // 2a. interface_occupancy.csv
    let iface_occ_path = out_dir.join("interface_occupancy.csv");
    let mut ranked_ifaces: Vec<((usize, usize), InterfaceAgg)> = iface_aggs.into_iter().collect();
    ranked_ifaces.sort_by(|a, b| {
        b.1.total_contacts
            .cmp(&a.1.total_contacts)
            .then_with(|| a.0.cmp(&b.0))
    });
    {
        let mut w = BufWriter::new(File::create(&iface_occ_path)?);
        writeln!(
            w,
            "chain_pair,chain1,chain2,chain1_type,chain2_type,n_frames,occupancy_pct,mean_contacts,max_contacts,dominant_types"
        )?;
        for &((c1, c2), ref agg) in &ranked_ifaces {
            let pct = agg.n_frames as f64 * 100.0 / total_f;
            let mean_c = agg.total_contacts as f64 / total_f;
            let mut dom: Vec<(usize, &str)> = InteractionKind::ALL
                .iter()
                .filter(|&&k| k != InteractionKind::VanDerWaals && agg.type_frames[k as usize] > 0)
                .map(|&k| (agg.type_frames[k as usize], k.as_str()))
                .collect();
            dom.sort_by(|a, b| b.0.cmp(&a.0));
            let dom_str: Vec<String> = dom
                .into_iter()
                .take(4)
                .map(|(cnt, name)| format!("{}({:.1}%)", name, cnt as f64 * 100.0 / total_f))
                .collect();
            writeln!(
                w,
                "{},{},{},{},{},{},{:.2},{:.2},{},\"{}\"",
                pair_label(sys, c1, c2),
                sys.chains[c1].id,
                sys.chains[c2].id,
                sys.chains[c1].chain_type,
                sys.chains[c2].chain_type,
                agg.n_frames,
                pct,
                mean_c,
                agg.max_contacts,
                dom_str.join("; ")
            )?;
        }
        w.flush()?;
    }

    // 2b. residue_occupancy.csv
    let mut ranked_res: Vec<(usize, usize)> = res_frame_count.iter().map(|(&k, &v)| (k, v)).collect();
    ranked_res.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let occ_path = out_dir.join("residue_occupancy.csv");
    {
        let mut w = BufWriter::new(File::create(&occ_path)?);
        write!(
            w,
            "chain,chain_type,residue,resnum,label,n_frames,occupancy_pct,mean_min_dist_A,dominant_types"
        )?;
        for t in INTERACTION_TYPES {
            write!(w, ",{}_pct", t)?;
        }
        writeln!(w)?;
        for &(ridx, cnt) in &ranked_res {
            let r = &sys.residues[ridx];
            let pct = cnt as f64 * 100.0 / total_f;
            let mean_d = res_dist_sum[&ridx] / cnt as f64;
            let tcounts = res_type_counts[&ridx];
            let mut dom: Vec<(usize, &str)> = InteractionKind::ALL
                .iter()
                .filter(|&&k| k != InteractionKind::VanDerWaals && tcounts[k as usize] > 0)
                .map(|&k| (tcounts[k as usize], k.as_str()))
                .collect();
            dom.sort_by(|a, b| b.0.cmp(&a.0));
            let dom_str: Vec<String> = dom
                .into_iter()
                .take(4)
                .map(|(c, nm)| format!("{}({:.1}%)", nm, c as f64 * 100.0 / total_f))
                .collect();
            write!(
                w,
                "{},{},{},{},{},{},{:.2},{:.3},\"{}\"",
                r.chain,
                sys.chains[r.chain_idx].chain_type,
                r.canon_resname,
                r.resnum,
                res_label(sys, ridx),
                cnt,
                pct,
                mean_d,
                dom_str.join("; ")
            )?;
            for c in tcounts {
                write!(w, ",{:.2}", c as f64 * 100.0 / total_f)?;
            }
            writeln!(w)?;
        }
        w.flush()?;
    }

    // 2c. contact_occupancy.csv (drives Dynamic 2D Interface Occupancy Map & Movie)
    let contact_occ_path = out_dir.join("contact_occupancy.csv");
    {
        let mut rows: Vec<(ContactKey, ContactAgg)> = contact_aggs.into_iter().collect();
        rows.sort_by(|a, b| b.1.n_frames.cmp(&a.1.n_frames).then_with(|| a.0.cmp(&b.0)));
        let mut w = BufWriter::new(File::create(&contact_occ_path)?);
        writeln!(
            w,
            "chain_pair,chain1,residue1,resnum1,label1,atom1,chain2,residue2,resnum2,label2,atom2,interaction_type,n_frames,occupancy_pct,res1_occupancy_pct,res2_occupancy_pct,mean_dist_A"
        )?;
        for (key, agg) in rows {
            let r1 = &sys.residues[key.res1];
            let r2 = &sys.residues[key.res2];
            let cp = chain_pair_key(sys, key.res1, key.res2);
            let occ_pct = agg.n_frames as f64 * 100.0 / total_f;
            let r1_pct = res_frame_count.get(&key.res1).copied().unwrap_or(0) as f64 * 100.0 / total_f;
            let r2_pct = res_frame_count.get(&key.res2).copied().unwrap_or(0) as f64 * 100.0 / total_f;
            let mean_d = agg.dist_sum / agg.n_frames.max(1) as f64;
            let best_a1 = agg
                .atom1_counts
                .into_iter()
                .max_by(|a, b| a.1.cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
                .map(|(idx, _)| idx)
                .unwrap_or(0);
            let best_a2 = agg
                .atom2_counts
                .into_iter()
                .max_by(|a, b| a.1.cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
                .map(|(idx, _)| idx)
                .unwrap_or(0);
            writeln!(
                w,
                "{},{},{},{},{},{},{},{},{},{},{},{},{},{:.2},{:.2},{:.2},{:.3}",
                pair_label(sys, cp.0, cp.1),
                r1.chain,
                r1.canon_resname,
                r1.resnum,
                res_label(sys, key.res1),
                sys.atoms[best_a1].name,
                r2.chain,
                r2.canon_resname,
                r2.resnum,
                res_label(sys, key.res2),
                sys.atoms[best_a2].name,
                key.kind.as_str(),
                agg.n_frames,
                occ_pct,
                r1_pct,
                r2_pct,
                mean_d
            )?;
        }
        w.flush()?;
    }

    // 3. ML-ready trajectory_fingerprints.csv
    if write_fingerprints {
        let fp_path = out_dir.join("trajectory_fingerprints.csv");
        let cols: Vec<ContactKey> = active_features.into_iter().collect();
        let col_index: HashMap<ContactKey, usize> =
            cols.iter().enumerate().map(|(i, &c)| (c, i)).collect();
        let mut w = BufWriter::new(File::create(&fp_path)?);
        write!(w, "frame_idx,time_ns")?;
        for c in &cols {
            write!(
                w,
                ",{}--{}:{}",
                res_label(sys, c.res1),
                res_label(sys, c.res2),
                c.kind.as_str()
            )?;
        }
        writeln!(w)?;
        let mut row = vec![0u8; cols.len()];
        for f in frames {
            row.fill(0);
            for feat in &f.features {
                if feat.kind == InteractionKind::VanDerWaals {
                    continue;
                }
                let k = ContactKey {
                    res1: feat.res1,
                    res2: feat.res2,
                    kind: feat.kind,
                };
                if let Some(&ci) = col_index.get(&k) {
                    row[ci] = 1;
                }
            }
            write!(w, "{},{:.6}", f.frame_idx, f.time_ps as f64 / 1000.0)?;
            for &bit in &row {
                write!(w, ",{}", bit)?;
            }
            writeln!(w)?;
        }
        w.flush()?;
    }

    // 4. engine_manifest.json
    let manifest_path = out_dir.join("engine_manifest.json");
    {
        let mut w = BufWriter::new(File::create(&manifest_path)?);
        writeln!(w, "{{")?;
        writeln!(w, "  \"engine\": \"pandappi-engine-rust\",")?;
        writeln!(w, "  \"complex_type\": \"{}\",", json_escape(&sys.complex_type))?;
        writeln!(w, "  \"n_frames\": {},", frames.len())?;
        writeln!(w, "  \"elapsed_sec\": {:.6},", elapsed_sec)?;
        writeln!(
            w,
            "  \"frames_per_sec\": {:.1},",
            if elapsed_sec > 0.0 {
                frames.len() as f64 / elapsed_sec
            } else {
                0.0
            }
        )?;
        let time_start_ns = frames.first().map_or(0.0, |f| f.time_ps as f64 / 1000.0);
        let time_end_ns = frames.last().map_or(0.0, |f| f.time_ps as f64 / 1000.0);
        writeln!(w, "  \"time_start_ns\": {:.6},", time_start_ns)?;
        writeln!(w, "  \"time_end_ns\": {:.6},", time_end_ns)?;
        writeln!(w, "  \"chains\": [")?;
        for (i, ch) in sys.chains.iter().enumerate() {
            let comma = if i + 1 < sys.chains.len() { "," } else { "" };
            writeln!(
                w,
                "    {{\"id\": \"{}\", \"type\": \"{}\", \"n_residues\": {}, \"n_atoms\": {}}}{}",
                json_escape(&ch.id),
                json_escape(&ch.chain_type),
                ch.n_residues,
                ch.n_atoms,
                comma
            )?;
        }
        writeln!(w, "  ],")?;
        writeln!(w, "  \"interfaces\": [")?;
        for (i, &((c1, c2), ref agg)) in ranked_ifaces.iter().enumerate() {
            let comma = if i + 1 < ranked_ifaces.len() { "," } else { "" };
            writeln!(
                w,
                "    {{\"pair\": \"{}\", \"chain1\": \"{}\", \"chain2\": \"{}\", \"chain1_type\": \"{}\", \"chain2_type\": \"{}\", \"occupancy_pct\": {:.2}, \"mean_contacts\": {:.2}}}{}",
                json_escape(&pair_label(sys, c1, c2)),
                json_escape(&sys.chains[c1].id),
                json_escape(&sys.chains[c2].id),
                json_escape(&sys.chains[c1].chain_type),
                json_escape(&sys.chains[c2].chain_type),
                agg.n_frames as f64 * 100.0 / total_f,
                agg.total_contacts as f64 / total_f,
                comma
            )?;
        }
        writeln!(w, "  ],")?;
        writeln!(
            w,
            "  \"summary_csv\": \"{}\",",
            json_escape(&summary_path.to_string_lossy())
        )?;
        writeln!(
            w,
            "  \"interface_occupancy_csv\": \"{}\",",
            json_escape(&iface_occ_path.to_string_lossy())
        )?;
        writeln!(
            w,
            "  \"occupancy_csv\": \"{}\",",
            json_escape(&occ_path.to_string_lossy())
        )?;
        writeln!(
            w,
            "  \"contact_occupancy_csv\": \"{}\",",
            json_escape(&contact_occ_path.to_string_lossy())
        )?;
        if write_fingerprints {
            writeln!(
                w,
                "  \"fingerprints_csv\": \"{}\",",
                json_escape(&out_dir.join("trajectory_fingerprints.csv").to_string_lossy())
            )?;
        } else {
            writeln!(w, "  \"fingerprints_csv\": null,")?;
        }
        writeln!(w, "  \"snapshots\": [")?;
        for (i, s) in snapshots.iter().enumerate() {
            let comma = if i + 1 < snapshots.len() { "," } else { "" };
            writeln!(
                w,
                "    {{\"frame_idx\": {}, \"step\": {}, \"time_ps\": {:.3}, \"time_ns\": {:.6}, \"label\": \"{}\", \"pdb_path\": \"{}\", \"n_specific\": {}, \"n_interactions\": {}}}{}",
                s.frame_idx,
                s.step,
                s.time_ps,
                s.time_ps as f64 / 1000.0,
                json_escape(&s.label),
                json_escape(&s.pdb_path.to_string_lossy()),
                s.n_specific,
                s.n_interactions,
                comma
            )?;
        }
        writeln!(w, "  ]")?;
        writeln!(w, "}}")?;
        w.flush()?;
    }

    Ok(())
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}
