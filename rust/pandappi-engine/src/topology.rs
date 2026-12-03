//! Fast topology and multi-model reader (PDB, multi-MODEL PDB, GROMACS GRO)
//! with automatic multi-chain segmentation for GRO files, complex classification
//! (protein-protein, protein-peptide, antibody-antigen, DNA/RNA-protein),
//! pre-computed chemical feature tables, and compact snapshot PDB export.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::Path;

use crate::geometry::Vec3;

pub const PEPTIDE_MAX_RESIDUES: usize = 30;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PolymerKind {
    Protein,
    Dna,
    Rna,
    Water,
    Other,
}

impl PolymerKind {
    pub fn as_str(self, n_residues: usize) -> &'static str {
        match self {
            PolymerKind::Protein => {
                if n_residues <= PEPTIDE_MAX_RESIDUES {
                    "peptide"
                } else {
                    "protein"
                }
            }
            PolymerKind::Dna => "dna",
            PolymerKind::Rna => "rna",
            PolymerKind::Water => "water",
            PolymerKind::Other => "other",
        }
    }
}

#[derive(Debug, Clone)]
pub struct AtomRecord {
    pub index: usize,
    pub serial: i32,
    pub name: String,
    pub resname: String,
    pub canon_resname: String,
    pub chain: String,
    pub resnum: i32,
    /// Monotonic residue block ID (disambiguates >99,999 wrapped GRO waters)
    pub res_uid: usize,
    pub element: String, // Uppercase normalized: "C", "N", "O", "P", "S", "CL", ...
    pub is_hetatm: bool,
    pub coord: Vec3,
}

#[derive(Debug, Clone)]
pub struct Topology {
    pub atoms: Vec<AtomRecord>,
    /// Multi-model frames when the input is a multi-MODEL PDB.
    pub models: Vec<Vec<[f32; 3]>>,
}

#[derive(Debug, Clone)]
pub struct ChainInfo {
    pub chain_idx: usize,
    pub id: String,
    pub polymer_kind: PolymerKind,
    pub chain_type: String,
    pub n_residues: usize,
    pub n_atoms: usize,
}

#[derive(Debug, Clone)]
pub struct RingDef {
    pub atom_indices: Vec<usize>,
    pub name: String,
}

#[derive(Debug, Clone)]
pub struct AmideDef {
    pub atom_indices: Vec<usize>,
    pub donor_idx: usize,
    pub acceptor_idx: usize,
    pub name: String,
}

#[derive(Debug, Clone)]
pub struct ResidueInfo {
    pub res_idx: usize,
    pub chain_idx: usize,
    pub chain: String,
    pub resname: String,
    pub canon_resname: String,
    pub resnum: i32,
    pub res_uid: usize,
    pub polymer_kind: PolymerKind,
    pub atom_indices: Vec<usize>,
    pub polar_atom_indices: Vec<usize>,
    pub carbon_atom_indices: Vec<usize>,
    pub pos_charged_indices: Vec<usize>,
    pub neg_charged_indices: Vec<usize>,
    pub salt_basic_indices: Vec<usize>,
    pub coord_atom_indices: Vec<usize>,
    pub is_hydrophobic: bool,
    pub is_ch_donor: bool,
    pub cys_sg: Option<usize>,
    pub met_sd: Option<usize>,
    pub ca_idx: Option<usize>,
    pub rings: Vec<RingDef>,
    pub amides: Vec<AmideDef>,
    pub halogens: Vec<(usize, usize)>, // (halogen_atom_idx, bonded_c_idx)
}

#[derive(Debug, Clone)]
pub struct PreparedSystem {
    pub atoms: Vec<AtomRecord>,
    pub chains: Vec<ChainInfo>,
    pub complex_type: String,
    pub residues: Vec<ResidueInfo>,
    /// Global atom index -> residue index (None for waters/metals/excluded chains)
    pub atom_to_res: Vec<Option<usize>>,
    /// Global atom index -> chain index (None for waters/metals/excluded chains)
    pub atom_to_chain: Vec<Option<usize>>,
    /// Selected macromolecular atom indices
    pub macromol_atom_indices: Vec<usize>,
    /// Polar heavy atoms (N/O/S) belonging to selected macromolecular chains
    pub polar_atom_indices: Vec<usize>,
    /// Metal-coordinating heavy atoms belonging to selected macromolecular chains
    pub coord_atom_indices: Vec<usize>,
    /// Water oxygen indices in the full topology
    pub water_o_indices: Vec<usize>,
    /// Metal ion atom indices in the full topology
    pub metal_indices: Vec<usize>,
}

pub fn is_water_resname(resname: &str) -> bool {
    matches!(
        resname,
        "HOH" | "WAT" | "H2O" | "DOD" | "TIP" | "TIP3" | "SOL" | "SPC" | "TIP4"
    )
}

pub fn is_metal_element(el: &str) -> bool {
    matches!(
        el,
        "ZN" | "CA" | "MG" | "FE" | "MN" | "CU" | "CO" | "NI" | "CD" | "HG" | "PT" | "NA" | "K"
    )
}

pub fn is_halogen_element(el: &str) -> bool {
    matches!(el, "F" | "CL" | "BR" | "I")
}

/// Normalize GROMACS / AMBER / CHARMM residue variants to canonical PDB 3-letter names.
pub fn canonical_resname(resname: &str) -> &'static str {
    match resname {
        "ALA" => "ALA",
        "ARG" => "ARG",
        "ASN" => "ASN",
        "ASP" | "ASH" => "ASP",
        "CYS" | "CYX" | "CYM" => "CYS",
        "GLN" => "GLN",
        "GLU" | "GLH" => "GLU",
        "GLY" => "GLY",
        "HIS" | "HID" | "HIE" | "HIP" | "HSD" | "HSE" | "HSP" => "HIS",
        "ILE" => "ILE",
        "LEU" => "LEU",
        "LYS" | "LYN" => "LYS",
        "MET" | "MSE" => "MET",
        "PHE" => "PHE",
        "PRO" => "PRO",
        "SER" => "SER",
        "THR" => "THR",
        "TRP" => "TRP",
        "TYR" => "TYR",
        "VAL" => "VAL",
        // DNA (standard PDB + GROMACS/AMBER terminal 5'/3' variants)
        "DA" | "DA5" | "DA3" | "DAN" | "ADE" => "DA",
        "DT" | "DT5" | "DT3" | "DTN" | "THY" => "DT",
        "DG" | "DG5" | "DG3" | "DGN" | "GUA" => "DG",
        "DC" | "DC5" | "DC3" | "DCN" | "CYT" => "DC",
        // RNA
        "A" | "RA" | "RA5" | "RA3" | "RAN" => "A",
        "U" | "RU" | "RU5" | "RU3" | "RUN" | "URA" => "U",
        "G" | "RG" | "RG5" | "RG3" | "RGN" => "G",
        "C" | "RC" | "RC5" | "RC3" | "RCN" => "C",
        _ => "",
    }
}

pub fn classify_residue(resname: &str) -> PolymerKind {
    if is_water_resname(resname) {
        return PolymerKind::Water;
    }
    match canonical_resname(resname) {
        "ALA" | "ARG" | "ASN" | "ASP" | "CYS" | "GLN" | "GLU" | "GLY" | "HIS" | "ILE" | "LEU"
        | "LYS" | "MET" | "PHE" | "PRO" | "SER" | "THR" | "TRP" | "TYR" | "VAL" => {
            PolymerKind::Protein
        }
        "DA" | "DT" | "DG" | "DC" => PolymerKind::Dna,
        "A" | "U" | "G" | "C" => PolymerKind::Rna,
        _ => PolymerKind::Other,
    }
}

fn is_hydrophobic_res(canon: &str) -> bool {
    matches!(
        canon,
        "ALA" | "VAL" | "LEU" | "ILE" | "MET" | "PHE" | "TRP" | "PRO" | "TYR"
    )
}

fn is_ch_donor_res(canon: &str) -> bool {
    matches!(
        canon,
        "ALA" | "VAL" | "LEU" | "ILE" | "PRO" | "MET" | "PHE" | "TRP" | "TYR" | "THR" | "SER"
            | "CYS" | "HIS" | "GLN" | "ASN" | "GLU" | "ASP" | "ARG" | "LYS"
            | "DA" | "DT" | "DG" | "DC" | "A" | "U" | "G" | "C"
    )
}

fn is_coordinating_atom(element: &str, atom_name: &str) -> bool {
    match element {
        "O" => matches!(
            atom_name,
            "OD1" | "OD2" | "OE1" | "OE2" | "OG" | "OG1" | "OH" | "OW" | "OP1" | "OP2" | "O1P"
                | "O2P"
        ),
        "N" => matches!(
            atom_name,
            "ND1" | "ND2" | "NE" | "NE1" | "NE2" | "NH1" | "NH2" | "NZ" | "N7"
        ),
        "S" => matches!(atom_name, "SD" | "SG"),
        _ => false,
    }
}

fn guess_element(atom_name: &str, raw_elem: &str, resname: &str, is_hetatm: bool) -> String {
    let re = raw_elem.trim().to_uppercase();
    if !re.is_empty() {
        let alpha: String = re.chars().filter(|c| c.is_ascii_alphabetic()).collect();
        if !alpha.is_empty() {
            return alpha;
        }
    }
    let trimmed = atom_name.trim().to_uppercase();
    let letters: String = trimmed
        .chars()
        .skip_while(|c| c.is_ascii_digit())
        .take_while(|c| c.is_ascii_alphabetic())
        .collect();
    if (is_hetatm || matches!(resname, "NA" | "CL" | "MG" | "CA" | "ZN" | "FE" | "MN" | "CU" | "CO" | "NI" | "CD" | "HG" | "PT" | "SOD" | "CLA" | "POT"))
        && letters.len() >= 2
    {
        let two = &letters[..2];
        if matches!(
            two,
            "CL" | "BR" | "ZN" | "MG" | "FE" | "CA" | "MN" | "CU" | "CO" | "NI" | "NA" | "CD"
                | "HG" | "PT" | "SE" | "SI"
        ) {
            return two.to_string();
        }
        if resname == "SOD" {
            return "NA".to_string();
        }
        if resname == "CLA" {
            return "CL".to_string();
        }
        if resname == "POT" {
            return "K".to_string();
        }
    }
    // Nucleic acid / protein common atoms
    if matches!(trimmed.as_str(), "OW" | "OH2") {
        return "O".to_string();
    }
    if matches!(trimmed.as_str(), "HW1" | "HW2" | "MW") {
        return "H".to_string();
    }
    letters
        .chars()
        .next()
        .map(|c| c.to_string())
        .unwrap_or_else(|| "C".to_string())
}

fn chain_id_for_index(idx: usize) -> String {
    const POOL: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
    let ch = POOL[idx % POOL.len()] as char;
    ch.to_string()
}

/// Load a PDB, multi-MODEL PDB, or GROMACS GRO topology file.
pub fn load_topology<P: AsRef<Path>>(path: P) -> io::Result<Topology> {
    let p = path.as_ref();
    let ext = p
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if ext == "gro" {
        load_gro(p)
    } else {
        load_pdb(p)
    }
}

fn load_pdb(path: &Path) -> io::Result<Topology> {
    let file = File::open(path)?;
    let reader = BufReader::with_capacity(256 * 1024, file);

    let mut first_model_atoms: Vec<AtomRecord> = Vec::new();
    let mut models: Vec<Vec<[f32; 3]>> = Vec::new();
    let mut current_coords: Vec<[f32; 3]> = Vec::new();
    let mut in_first_model = true;
    let mut saw_model_record = false;

    let mut current_res_uid: usize = 0;
    let mut prev_res_sig: Option<(String, String, i32, bool)> = None;

    for line_res in reader.lines() {
        let line = line_res?;
        if line.starts_with("MODEL") {
            saw_model_record = true;
            current_coords.clear();
            continue;
        }
        if line.starts_with("ENDMDL") {
            if !current_coords.is_empty() {
                models.push(std::mem::take(&mut current_coords));
            }
            in_first_model = false;
            continue;
        }
        if !(line.starts_with("ATOM  ") || line.starts_with("HETATM")) {
            continue;
        }
        if line.len() < 54 {
            continue;
        }
        let x: f64 = line[30..38].trim().parse().unwrap_or(0.0);
        let y: f64 = line[38..46].trim().parse().unwrap_or(0.0);
        let z: f64 = line[46..54].trim().parse().unwrap_or(0.0);
        current_coords.push([x as f32, y as f32, z as f32]);

        if in_first_model {
            let is_hetatm = line.starts_with("HETATM");
            let serial: i32 = line[6..11]
                .trim()
                .parse()
                .unwrap_or(first_model_atoms.len() as i32 + 1);
            let name = line[12..16].trim().to_string();
            let resname = line[17..20].trim().to_uppercase();
            let canon = {
                let c = canonical_resname(&resname);
                if c.is_empty() {
                    resname.clone()
                } else {
                    c.to_string()
                }
            };
            let chain_raw = line.get(21..22).unwrap_or(" ").trim();
            let chain = if chain_raw.is_empty() {
                "A".to_string()
            } else {
                chain_raw.to_string()
            };
            let resnum: i32 = line[22..26].trim().parse().unwrap_or(0);
            let sig = (chain.clone(), resname.clone(), resnum, is_hetatm);
            if prev_res_sig.as_ref() != Some(&sig) {
                current_res_uid += 1;
                prev_res_sig = Some(sig);
            }
            let raw_elem = line.get(76..78).unwrap_or("");
            let element = guess_element(&name, raw_elem, &resname, is_hetatm);
            let idx = first_model_atoms.len();
            first_model_atoms.push(AtomRecord {
                index: idx,
                serial,
                name,
                resname,
                canon_resname: canon,
                chain,
                resnum,
                res_uid: current_res_uid,
                element,
                is_hetatm,
                coord: Vec3::new(x, y, z),
            });
        }
    }

    if !current_coords.is_empty() {
        models.push(current_coords);
    }
    if first_model_atoms.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("No atoms could be read from {}", path.display()),
        ));
    }
    if !saw_model_record && models.is_empty() {
        let coords = first_model_atoms
            .iter()
            .map(|a| [a.coord.x as f32, a.coord.y as f32, a.coord.z as f32])
            .collect();
        models.push(coords);
    }

    Ok(Topology {
        atoms: first_model_atoms,
        models,
    })
}

/// Load a GROMACS `.gro` file (coordinates nm -> Angstrom) and automatically
/// segment macromolecular polymer chains (protein, peptide, antibody, DNA, RNA)
/// into distinct PDB chain IDs (`A`, `B`, `C`, ...) using polymer transitions,
/// residue numbering resets, terminal caps, and backbone bond continuity.
fn load_gro(path: &Path) -> io::Result<Topology> {
    let file = File::open(path)?;
    let reader = BufReader::with_capacity(256 * 1024, file);
    let mut lines = reader.lines();
    let _title = lines
        .next()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "Empty GRO file"))??;
    let natoms_line = lines.next().ok_or_else(|| {
        io::Error::new(io::ErrorKind::InvalidData, "Missing atom count in GRO file")
    })??;
    let natoms: usize = natoms_line.trim().parse().map_err(|e| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Invalid GRO natoms: {}", e),
        )
    })?;

    let mut atoms = Vec::with_capacity(natoms);
    let mut coords = Vec::with_capacity(natoms);
    let mut current_res_uid: usize = 0;
    let mut prev_res_sig: Option<(i32, String)> = None;

    // Track residue blocks for automatic multi-chain assignment
    struct GroBlock {
        resnum: i32,
        resname: String,
        kind: PolymerKind,
        start_idx: usize,
        end_idx: usize,
        atom_c: Option<Vec3>,
        atom_n: Option<Vec3>,
        atom_o3p: Option<Vec3>,
        atom_p: Option<Vec3>,
    }
    let mut blocks: Vec<GroBlock> = Vec::new();

    for i in 0..natoms {
        let line = lines.next().ok_or_else(|| {
            io::Error::new(io::ErrorKind::UnexpectedEof, "Truncated GRO atom section")
        })??;
        if line.len() < 44 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Short GRO atom line {}", i + 3),
            ));
        }
        let resnum: i32 = line[0..5].trim().parse().unwrap_or(0);
        let resname = line[5..10].trim().to_uppercase();
        let name = line[10..15].trim().to_string();
        let serial: i32 = line[15..20].trim().parse().unwrap_or(i as i32 + 1);
        let x = line[20..28].trim().parse::<f64>().unwrap_or(0.0) * 10.0;
        let y = line[28..36].trim().parse::<f64>().unwrap_or(0.0) * 10.0;
        let z = line[36..44].trim().parse::<f64>().unwrap_or(0.0) * 10.0;
        let coord = Vec3::new(x, y, z);

        let kind = classify_residue(&resname);
        let is_hetatm = matches!(kind, PolymerKind::Water | PolymerKind::Other);
        let canon = {
            let c = canonical_resname(&resname);
            if c.is_empty() {
                resname.clone()
            } else {
                c.to_string()
            }
        };
        let element = guess_element(&name, "", &resname, is_hetatm);

        let sig = (resnum, resname.clone());
        if prev_res_sig.as_ref() != Some(&sig) {
            current_res_uid += 1;
            prev_res_sig = Some(sig);
            blocks.push(GroBlock {
                resnum,
                resname: resname.clone(),
                kind,
                start_idx: i,
                end_idx: i + 1,
                atom_c: None,
                atom_n: None,
                atom_o3p: None,
                atom_p: None,
            });
        } else if let Some(b) = blocks.last_mut() {
            b.end_idx = i + 1;
        }

        if let Some(b) = blocks.last_mut() {
            match name.as_str() {
                "C" => b.atom_c = Some(coord),
                "N" => b.atom_n = Some(coord),
                "O3'" | "O3*" => b.atom_o3p = Some(coord),
                "P" => b.atom_p = Some(coord),
                _ => {}
            }
        }

        coords.push([x as f32, y as f32, z as f32]);
        atoms.push(AtomRecord {
            index: i,
            serial,
            name,
            resname,
            canon_resname: canon,
            chain: "A".to_string(),
            resnum,
            res_uid: current_res_uid,
            element,
            is_hetatm,
            coord,
        });
    }

    // Assign chain IDs to polymeric blocks
    let mut next_chain_idx: usize = 0;
    let mut current_chain: Option<String> = None;
    let mut prev_poly: Option<&GroBlock> = None;

    for blk in &blocks {
        let is_poly = matches!(
            blk.kind,
            PolymerKind::Protein | PolymerKind::Dna | PolymerKind::Rna
        );
        if !is_poly {
            // Non-polymer (water/ion/lipid/ligand): break any active polymer chain
            prev_poly = None;
            let ch = if blk.kind == PolymerKind::Water {
                "W".to_string()
            } else {
                "Z".to_string()
            };
            for a in &mut atoms[blk.start_idx..blk.end_idx] {
                a.chain = ch.clone();
            }
            continue;
        }

        let start_new = match prev_poly {
            None => true,
            Some(prev) => {
                if prev.kind != blk.kind {
                    true
                } else if prev.resname.ends_with('3') || blk.resname.ends_with('5') {
                    true
                } else if blk.resnum <= prev.resnum && !(prev.resnum == 99999 && blk.resnum <= 1) {
                    true
                } else {
                    // Backbone bond continuity check (2.5 A cutoff)
                    match blk.kind {
                        PolymerKind::Protein => match (prev.atom_c, blk.atom_n) {
                            (Some(c), Some(n)) => c.dist(n) > 2.5,
                            _ => false,
                        },
                        PolymerKind::Dna | PolymerKind::Rna => match (prev.atom_o3p, blk.atom_p) {
                            (Some(o3), Some(p)) => o3.dist(p) > 2.5,
                            _ => false,
                        },
                        _ => false,
                    }
                }
            }
        };

        if start_new {
            let ch = chain_id_for_index(next_chain_idx);
            next_chain_idx += 1;
            current_chain = Some(ch);
        }
        let ch = current_chain.as_ref().unwrap().clone();
        for a in &mut atoms[blk.start_idx..blk.end_idx] {
            a.chain = ch.clone();
        }
        prev_poly = Some(blk);
    }

    Ok(Topology {
        atoms,
        models: vec![coords],
    })
}

fn ring_templates(canon_resname: &str) -> &'static [(&'static str, &'static [&'static str])] {
    const PHE_TYR: &[(&str, &[&str])] = &[("CG-CD1-CD2-CE1-CE2-CZ", &["CG", "CD1", "CD2", "CE1", "CE2", "CZ"])];
    const TRP: &[(&str, &[&str])] = &[
        ("CG-CD1-NE1-CE2-CD2", &["CG", "CD1", "NE1", "CE2", "CD2"]),
        ("CE2-CD2-CE3-CZ3-CH2-CZ2", &["CE2", "CD2", "CE3", "CZ3", "CH2", "CZ2"]),
    ];
    const HIS: &[(&str, &[&str])] = &[("CG-ND1-CD2-CE1-NE2", &["CG", "ND1", "CD2", "CE1", "NE2"])];
    const PURINE: &[(&str, &[&str])] = &[
        ("N9-C8-N7-C5-C4", &["N9", "C8", "N7", "C5", "C4"]),
        ("N1-C2-N3-C4-C5-C6", &["N1", "C2", "N3", "C4", "C5", "C6"]),
    ];
    const PYRIMIDINE: &[(&str, &[&str])] = &[("N1-C2-N3-C4-C5-C6", &["N1", "C2", "N3", "C4", "C5", "C6"])];

    match canon_resname {
        "PHE" | "TYR" => PHE_TYR,
        "TRP" => TRP,
        "HIS" => HIS,
        "DA" | "DG" | "A" | "G" => PURINE,
        "DT" | "DC" | "U" | "C" => PYRIMIDINE,
        _ => &[],
    }
}

fn classify_complex_type(chains: &[ChainInfo]) -> String {
    let has_dna = chains.iter().any(|c| c.polymer_kind == PolymerKind::Dna);
    let has_rna = chains.iter().any(|c| c.polymer_kind == PolymerKind::Rna);
    let has_protein = chains.iter().any(|c| c.chain_type == "protein");
    let has_peptide = chains.iter().any(|c| c.chain_type == "peptide");

    if has_dna && has_rna && (has_protein || has_peptide) {
        return "protein-nucleic-acid".to_string();
    }
    if has_dna && (has_protein || has_peptide) {
        return "protein-dna".to_string();
    }
    if has_rna && (has_protein || has_peptide) {
        return "protein-rna".to_string();
    }
    if has_protein && has_peptide {
        return "protein-peptide".to_string();
    }
    // Check canonical antibody chain naming (H + L with at least one antigen chain)
    let ids: HashSet<&str> = chains.iter().map(|c| c.id.as_str()).collect();
    if ids.contains("H") && ids.contains("L") && chains.len() >= 3 {
        return "antibody-antigen".to_string();
    }
    if has_protein {
        return "protein-protein".to_string();
    }
    if has_dna || has_rna {
        return "nucleic-acid".to_string();
    }
    "complex".to_string()
}

/// Prepare a topology for fast per-frame multi-chain PPI interaction detection.
pub fn prepare_system(
    atoms: Vec<AtomRecord>,
    selected_chains: Option<&[String]>,
) -> io::Result<PreparedSystem> {
    let chain_filter: Option<HashSet<String>> = selected_chains.map(|cs| {
        cs.iter()
            .map(|c| c.trim().to_string())
            .filter(|c| !c.is_empty())
            .collect()
    });

    let n = atoms.len();
    let mut atom_to_res: Vec<Option<usize>> = vec![None; n];
    let mut atom_to_chain: Vec<Option<usize>> = vec![None; n];
    let mut water_o_indices: Vec<usize> = Vec::new();
    let mut metal_indices: Vec<usize> = Vec::new();

    // Group non-HETATM macromolecular residues by res_uid while preserving order
    let mut chain_order: Vec<String> = Vec::new();
    let mut chain_map: HashMap<String, usize> = HashMap::new();
    let mut chain_res_counts: Vec<usize> = Vec::new();
    let mut chain_atom_counts: Vec<usize> = Vec::new();
    let mut chain_kind_counts: Vec<[usize; 3]> = Vec::new(); // [prot, dna, rna]

    let mut res_order: Vec<usize> = Vec::new();
    let mut res_groups: HashMap<usize, Vec<usize>> = HashMap::new();

    for (idx, a) in atoms.iter().enumerate() {
        if is_water_resname(&a.resname) {
            if a.element == "O" {
                water_o_indices.push(idx);
            }
            continue;
        }
        if a.is_hetatm {
            if is_metal_element(&a.element) {
                metal_indices.push(idx);
            }
            continue;
        }
        if let Some(ref cf) = chain_filter {
            if !cf.contains(&a.chain) {
                continue;
            }
        }
        if !res_groups.contains_key(&a.res_uid) {
            res_order.push(a.res_uid);
        }
        res_groups.entry(a.res_uid).or_default().push(idx);
    }

    if let Some(ref cf) = chain_filter {
        let present: HashSet<String> = res_order
            .iter()
            .map(|uid| atoms[res_groups[uid][0]].chain.clone())
            .collect();
        for wanted in cf {
            if !present.contains(wanted) {
                let mut avail: Vec<String> = atoms
                    .iter()
                    .filter(|a| !a.is_hetatm && !is_water_resname(&a.resname))
                    .map(|a| a.chain.clone())
                    .collect::<HashSet<_>>()
                    .into_iter()
                    .collect();
                avail.sort();
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!(
                        "Chain '{}' not found in structure. Available chains: {}",
                        wanted,
                        avail.join(", ")
                    ),
                ));
            }
        }
    }

    if res_order.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "No macromolecular residues found in topology",
        ));
    }

    let mut residues: Vec<ResidueInfo> = Vec::with_capacity(res_order.len());
    let mut macromol_atom_indices: Vec<usize> = Vec::new();
    let mut polar_atom_indices: Vec<usize> = Vec::new();
    let mut coord_atom_indices: Vec<usize> = Vec::new();

    for uid in res_order {
        let idxs = &res_groups[&uid];
        let first = &atoms[idxs[0]];
        let chain_idx = if let Some(&ci) = chain_map.get(&first.chain) {
            ci
        } else {
            let ci = chain_order.len();
            chain_order.push(first.chain.clone());
            chain_map.insert(first.chain.clone(), ci);
            chain_res_counts.push(0);
            chain_atom_counts.push(0);
            chain_kind_counts.push([0, 0, 0]);
            ci
        };

        let pkind = classify_residue(&first.resname);
        chain_res_counts[chain_idx] += 1;
        chain_atom_counts[chain_idx] += idxs.len();
        match pkind {
            PolymerKind::Protein => chain_kind_counts[chain_idx][0] += 1,
            PolymerKind::Dna => chain_kind_counts[chain_idx][1] += 1,
            PolymerKind::Rna => chain_kind_counts[chain_idx][2] += 1,
            _ => {}
        }

        let res_idx = residues.len();
        let canon = first.canon_resname.clone();
        let mut by_name: HashMap<&str, usize> = HashMap::with_capacity(idxs.len());
        let mut polar = Vec::new();
        let mut carbons = Vec::new();
        let mut coord_atoms = Vec::new();
        let mut cys_sg = None;
        let mut met_sd = None;
        let mut ca_idx = None;
        let mut halogens = Vec::new();

        for &aidx in idxs {
            let a = &atoms[aidx];
            atom_to_res[aidx] = Some(res_idx);
            atom_to_chain[aidx] = Some(chain_idx);
            macromol_atom_indices.push(aidx);
            by_name.entry(a.name.as_str()).or_insert(aidx);

            if matches!(a.element.as_str(), "N" | "O" | "S") {
                polar.push(aidx);
                polar_atom_indices.push(aidx);
            }
            if a.element == "C" {
                carbons.push(aidx);
            }
            if is_coordinating_atom(&a.element, &a.name) {
                coord_atoms.push(aidx);
                coord_atom_indices.push(aidx);
            }
            if canon == "CYS" && a.name == "SG" {
                cys_sg = Some(aidx);
            }
            if canon == "MET" && a.name == "SD" {
                met_sd = Some(aidx);
            }
            if a.name == "CA" {
                ca_idx = Some(aidx);
            }
        }

        // Charged atoms (amino acids + DNA/RNA phosphate oxygens)
        let mut pos_charged = Vec::new();
        let mut salt_basic = Vec::new();
        match canon.as_str() {
            "ARG" => {
                for nm in ["NH1", "NH2", "NE"] {
                    if let Some(&i) = by_name.get(nm) {
                        pos_charged.push(i);
                        if nm != "NE" {
                            salt_basic.push(i);
                        }
                    }
                }
            }
            "LYS" => {
                if let Some(&i) = by_name.get("NZ") {
                    pos_charged.push(i);
                    salt_basic.push(i);
                }
            }
            "HIS" => {
                for nm in ["ND1", "NE2"] {
                    if let Some(&i) = by_name.get(nm) {
                        pos_charged.push(i);
                        salt_basic.push(i);
                    }
                }
            }
            _ => {}
        }

        let mut neg_charged = Vec::new();
        match canon.as_str() {
            "ASP" => {
                for nm in ["OD1", "OD2"] {
                    if let Some(&i) = by_name.get(nm) {
                        neg_charged.push(i);
                    }
                }
            }
            "GLU" => {
                for nm in ["OE1", "OE2"] {
                    if let Some(&i) = by_name.get(nm) {
                        neg_charged.push(i);
                    }
                }
            }
            "DA" | "DT" | "DG" | "DC" | "A" | "U" | "G" | "C" => {
                for nm in ["OP1", "OP2", "O1P", "O2P"] {
                    if let Some(&i) = by_name.get(nm) {
                        neg_charged.push(i);
                    }
                }
            }
            _ => {}
        }

        // Aromatic rings (PHE, TYR, TRP, HIS, DNA/RNA nucleobases)
        let mut rings = Vec::new();
        for &(rname, anames) in ring_templates(&canon) {
            let mut ridxs = Vec::with_capacity(anames.len());
            let mut complete = true;
            for &nm in anames {
                if let Some(&ai) = by_name.get(nm) {
                    ridxs.push(ai);
                } else {
                    complete = false;
                    break;
                }
            }
            if complete {
                rings.push(RingDef {
                    atom_indices: ridxs,
                    name: rname.to_string(),
                });
            }
        }

        // Amide groups (ASN/GLN side-chain + non-PRO protein backbone)
        let mut amides = Vec::new();
        if canon == "ASN" {
            if let (Some(&d), Some(&c), Some(&o)) =
                (by_name.get("ND2"), by_name.get("CG"), by_name.get("OD1"))
            {
                amides.push(AmideDef {
                    atom_indices: vec![d, c, o],
                    donor_idx: d,
                    acceptor_idx: o,
                    name: "ND2-CG-OD1".to_string(),
                });
            }
        } else if canon == "GLN" {
            if let (Some(&d), Some(&c), Some(&o)) =
                (by_name.get("NE2"), by_name.get("CD"), by_name.get("OE1"))
            {
                amides.push(AmideDef {
                    atom_indices: vec![d, c, o],
                    donor_idx: d,
                    acceptor_idx: o,
                    name: "NE2-CD-OE1".to_string(),
                });
            }
        }
        if pkind == PolymerKind::Protein && canon != "PRO" {
            if let (Some(&n_i), Some(&c_i), Some(&o_i)) =
                (by_name.get("N"), by_name.get("C"), by_name.get("O"))
            {
                amides.push(AmideDef {
                    atom_indices: vec![n_i, c_i, o_i],
                    donor_idx: n_i,
                    acceptor_idx: o_i,
                    name: "N-C-O".to_string(),
                });
            }
        }

        // Halogens bonded to C within same residue (< 2.0 A)
        for &aidx in idxs {
            if is_halogen_element(&atoms[aidx].element) {
                let mut best_c = None;
                let mut best_d = 2.0;
                for &cidx in &carbons {
                    let d = atoms[aidx].coord.dist(atoms[cidx].coord);
                    if d < best_d {
                        best_d = d;
                        best_c = Some(cidx);
                    }
                }
                if let Some(cidx) = best_c {
                    halogens.push((aidx, cidx));
                }
            }
        }

        residues.push(ResidueInfo {
            res_idx,
            chain_idx,
            chain: first.chain.clone(),
            resname: first.resname.clone(),
            canon_resname: canon.clone(),
            resnum: first.resnum,
            res_uid: uid,
            polymer_kind: pkind,
            atom_indices: idxs.clone(),
            polar_atom_indices: polar,
            carbon_atom_indices: carbons,
            pos_charged_indices: pos_charged,
            neg_charged_indices: neg_charged,
            salt_basic_indices: salt_basic,
            coord_atom_indices: coord_atoms,
            is_hydrophobic: is_hydrophobic_res(&canon),
            is_ch_donor: is_ch_donor_res(&canon),
            cys_sg,
            met_sd,
            ca_idx,
            rings,
            amides,
            halogens,
        });
    }

    let chains: Vec<ChainInfo> = chain_order
        .into_iter()
        .enumerate()
        .map(|(ci, id)| {
            let [cp, cd, cr] = chain_kind_counts[ci];
            let pkind = if cd >= cp && cd >= cr && cd > 0 {
                PolymerKind::Dna
            } else if cr >= cp && cr >= cd && cr > 0 {
                PolymerKind::Rna
            } else if cp > 0 {
                PolymerKind::Protein
            } else {
                PolymerKind::Other
            };
            let n_res = chain_res_counts[ci];
            ChainInfo {
                chain_idx: ci,
                id,
                polymer_kind: pkind,
                chain_type: pkind.as_str(n_res).to_string(),
                n_residues: n_res,
                n_atoms: chain_atom_counts[ci],
            }
        })
        .collect();

    let complex_type = classify_complex_type(&chains);

    Ok(PreparedSystem {
        atoms,
        chains,
        complex_type,
        residues,
        atom_to_res,
        atom_to_chain,
        macromol_atom_indices,
        polar_atom_indices,
        coord_atom_indices,
        water_o_indices,
        metal_indices,
    })
}

/// Write a single snapshot PDB containing all selected macromolecular chains
/// (with clean PDB chain IDs and canonical residue names so BioPython & PandaPPI
/// parse GRO-derived trajectories identically to PDBs), plus metals and waters
/// within `water_shell_a` of the macromolecular complex.
pub fn write_snapshot_pdb<P: AsRef<Path>>(
    sys: &PreparedSystem,
    coords: &[[f32; 3]],
    out_path: P,
    water_shell_a: f64,
    time_ps: f32,
) -> io::Result<()> {
    // Compute macromolecular AABB for fast explicit-solvent filtering
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut min_z = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    let mut max_z = f64::NEG_INFINITY;
    for &idx in &sys.macromol_atom_indices {
        let c = coords[idx];
        min_x = min_x.min(c[0] as f64);
        min_y = min_y.min(c[1] as f64);
        min_z = min_z.min(c[2] as f64);
        max_x = max_x.max(c[0] as f64);
        max_y = max_y.max(c[1] as f64);
        max_z = max_z.max(c[2] as f64);
    }

    // Collect water res_uids whose oxygen is within water_shell_a of any polar macromol atom
    let mut keep_waters: HashSet<usize> = HashSet::new();
    if !sys.water_o_indices.is_empty() && water_shell_a > 0.0 {
        let pad = water_shell_a;
        let r2 = pad * pad;
        let mut grid = crate::spatial_hash::SpatialGrid::with_capacity(
            pad.max(3.5),
            sys.polar_atom_indices.len() / 2 + 16,
        );
        for &pidx in &sys.polar_atom_indices {
            let c = coords[pidx];
            grid.insert(pidx, Vec3::new(c[0] as f64, c[1] as f64, c[2] as f64));
        }
        for &widx in &sys.water_o_indices {
            let c = coords[widx];
            let wp = Vec3::new(c[0] as f64, c[1] as f64, c[2] as f64);
            if wp.x < min_x - pad
                || wp.x > max_x + pad
                || wp.y < min_y - pad
                || wp.y > max_y + pad
                || wp.z < min_z - pad
                || wp.z > max_z + pad
            {
                continue;
            }
            let mut near = false;
            grid.query_radius(wp, pad, |pidx| {
                if !near {
                    let pc = coords[pidx];
                    let p = Vec3::new(pc[0] as f64, pc[1] as f64, pc[2] as f64);
                    if wp.dist_sq(p) <= r2 {
                        near = true;
                    }
                }
            });
            if near {
                keep_waters.insert(sys.atoms[widx].res_uid);
            }
        }
    }

    let mut w = BufWriter::with_capacity(128 * 1024, File::create(out_path)?);
    writeln!(
        w,
        "REMARK   Generated by pandappi-engine (complex={}, t={:.3} ps / {:.4} ns)",
        sys.complex_type,
        time_ps,
        time_ps as f64 / 1000.0
    )?;

    let mut serial: i32 = 1;
    let mut prev_chain: Option<&str> = None;

    // 1. Write macromolecular chains in residue order
    for res in &sys.residues {
        if let Some(pc) = prev_chain {
            if pc != res.chain.as_str() {
                writeln!(w, "TER")?;
            }
        }
        prev_chain = Some(res.chain.as_str());
        for &aidx in &res.atom_indices {
            let a = &sys.atoms[aidx];
            let c = coords[aidx];
            let res3 = if a.canon_resname.len() <= 3 {
                a.canon_resname.as_str()
            } else {
                &a.resname[..a.resname.len().min(3)]
            };
            write_pdb_atom_line(
                &mut w,
                "ATOM  ",
                serial,
                &a.name,
                res3,
                &a.chain,
                a.resnum,
                c,
                &a.element,
            )?;
            serial = (serial % 99999) + 1;
        }
    }
    if prev_chain.is_some() {
        writeln!(w, "TER")?;
    }

    // 2. Write coordinated metals
    let metal_set: HashSet<usize> = sys.metal_indices.iter().copied().collect();
    for &midx in &sys.metal_indices {
        let a = &sys.atoms[midx];
        let c = coords[midx];
        let res3 = &a.resname[..a.resname.len().min(3)];
        write_pdb_atom_line(
            &mut w,
            "HETATM",
            serial,
            &a.name,
            res3,
            &a.chain,
            a.resnum,
            c,
            &a.element,
        )?;
        serial = (serial % 99999) + 1;
    }

    // 3. Write kept shell waters (normalized to HOH / O so PandaPPI detects water bridges!)
    let mut wat_resnum: i32 = 1;
    let mut wat_uid_map: HashMap<usize, i32> = HashMap::new();
    for a in &sys.atoms {
        if metal_set.contains(&a.index) {
            continue;
        }
        if !keep_waters.contains(&a.res_uid) {
            continue;
        }
        let rn = *wat_uid_map.entry(a.res_uid).or_insert_with(|| {
            let v = wat_resnum;
            wat_resnum = (wat_resnum % 9999) + 1;
            v
        });
        let aname = if a.element == "O" { "O" } else { a.name.as_str() };
        let c = coords[a.index];
        write_pdb_atom_line(
            &mut w,
            "HETATM",
            serial,
            aname,
            "HOH",
            "W",
            rn,
            c,
            &a.element,
        )?;
        serial = (serial % 99999) + 1;
    }

    writeln!(w, "END")?;
    w.flush()?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn write_pdb_atom_line<W: Write>(
    w: &mut W,
    rec: &str,
    serial: i32,
    atom_name: &str,
    resname: &str,
    chain: &str,
    resnum: i32,
    c: [f32; 3],
    element: &str,
) -> io::Result<()> {
    let ch = chain.chars().next().unwrap_or('A');
    let aname = if atom_name.len() >= 4 {
        format!("{:<4}", &atom_name[..4])
    } else if element.len() == 2 {
        format!("{:<4}", atom_name)
    } else {
        format!(" {:<3}", atom_name)
    };
    let rn = resnum.clamp(-999, 9999);
    let el2 = &element[..element.len().min(2)];
    writeln!(
        w,
        "{}{:5} {} {:>3} {}{:4}    {:8.3}{:8.3}{:8.3}  1.00  0.00          {:>2}",
        rec, serial, aname, resname, ch, rn, c[0], c[1], c[2], el2
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gro_auto_segments_protein_peptide_and_dna_chains() {
        // Synthetic GRO with a 2-res protein, a 2-res peptide (reset resnum), a 2-res DNA, and 1 SOL
        let gro = "\
PandaPPI GRO test
    9
    1ALA      N    1   0.000   0.000   0.000
    1ALA      C    2   0.150   0.000   0.000
    2GLY      N    3   0.283   0.000   0.000
    2GLY      C    4   0.430   0.000   0.000
    1TYR      N    5   1.000   0.000   0.000
    1TYR      C    6   1.150   0.000   0.000
    1DA5     O3'   7   2.000   0.000   0.000
    2DT3      P    8   2.160   0.000   0.000
    3SOL     OW    9   0.500   0.500   0.500
   5.00000   5.00000   5.00000
";
        let tmp = std::env::temp_dir().join("pandappi_test_gro_chains.gro");
        std::fs::write(&tmp, gro).unwrap();
        let topo = load_topology(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);
        let sys = prepare_system(topo.atoms, None).unwrap();
        assert_eq!(sys.chains.len(), 3);
        assert_eq!(sys.chains[0].id, "A");
        assert_eq!(sys.chains[1].id, "B");
        assert_eq!(sys.chains[2].id, "C");
        assert_eq!(sys.chains[2].polymer_kind, PolymerKind::Dna);
        assert_eq!(sys.complex_type, "protein-dna");
        assert_eq!(sys.water_o_indices.len(), 1);
    }
}
