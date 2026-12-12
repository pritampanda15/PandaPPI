"""
Structure-prediction confidence loader (AlphaFold 3, Boltz-1/2, Chai-1, and
pLDDT-encoded PDB B-factors) for PandaPPI.

Supports:
  - AlphaFold 3 ``summary_confidences.json`` and ``full_data_*.json``
  - Boltz ``confidence_*.json`` (``confidence_score``, ``ptm``, ``iptm``, ``chains_ptm``)
  - Chai-1 confidence JSON / NPZ summaries (``aggregate_score``, ``ptm``, ``iptm``, ``plddt``)
  - Automatic detection of pLDDT stored in PDB/mmCIF B-factors (0–100 or 0–1 scale)
"""
import json
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def _extract_bfactor_plddt(structure) -> Dict[Tuple[str, int], float]:
    """Read per-residue mean B-factor from model 0 as pLDDT (scaling 0–1 -> 0–100 if needed)."""
    per_res: Dict[Tuple[str, int], float] = {}
    vals: List[float] = []
    model = structure[0]
    for chain in model:
        for res in chain:
            if res.id[0] != ' ':
                continue
            bs = [float(a.get_bfactor()) for a in res]
            if bs:
                m = float(np.mean(bs))
                per_res[(chain.id, int(res.id[1]))] = m
                vals.append(m)
    if not vals:
        return {}
    mx = max(vals)
    mn = min(vals)
    # 0–1 scale pLDDT (e.g., Boltz/ESMFold PDB output) -> scale to 0–100
    if 0.0 <= mn and mx <= 1.001 and mx > 0.0:
        per_res = {k: v * 100.0 for k, v in per_res.items()}
    return per_res


def _looks_like_plddt_bfactor(structure) -> bool:
    """Heuristic check for whether PDB B-factors represent pLDDT rather than crystallographic B."""
    vals = []
    for chain in structure[0]:
        for res in chain:
            if res.id[0] != ' ':
                continue
            for a in res:
                vals.append(float(a.get_bfactor()))
                break
    if len(vals) < 5:
        return False
    arr = np.asarray(vals)
    # AlphaFold / Boltz pLDDT values lie cleanly in [0, 100] with typical mean > 55 and max <= 100
    if arr.min() >= 0.0 and arr.max() <= 1.001 and arr.mean() > 0.4:
        return True
    if arr.min() >= 15.0 and arr.max() <= 100.0 and float(np.percentile(arr, 90)) >= 75.0:
        # Crystallographic B-factors vary across atoms within a residue; pLDDT is constant per residue
        same_within_res = 0
        checked = 0
        for chain in structure[0]:
            for res in chain:
                if res.id[0] != ' ':
                    continue
                bs = [float(a.get_bfactor()) for a in res]
                if len(bs) >= 4:
                    checked += 1
                    if max(bs) - min(bs) < 0.05:
                        same_within_res += 1
                if checked >= 20:
                    break
            if checked >= 20:
                break
        if checked >= 5 and same_within_res / checked >= 0.8:
            return True
    return False


def load_confidence(structure, confidence_file: Optional[str] = None) -> Dict[str, Any]:
    """
    Load per-residue pLDDT and global ipTM / pTM / interface PAE metrics.

    Args:
        structure: BioPython Structure object.
        confidence_file: Optional path to AF3 / Boltz / Chai-1 confidence JSON.

    Returns:
        Dict with keys:
          ``source``: str ('alphafold3' | 'boltz' | 'chai1' | 'pdb_plddt' | 'none')
          ``per_residue_plddt``: {(chain_id, resnum): float}
          ``iptm``: Optional[float]
          ``ptm``: Optional[float]
          ``ranking_score``: Optional[float]
          ``interface_pae``: Optional[float]
          ``pae_matrix``: Optional[np.ndarray]
    """
    out: Dict[str, Any] = {
        'source': 'none',
        'per_residue_plddt': {},
        'iptm': None,
        'ptm': None,
        'ranking_score': None,
        'interface_pae': None,
        'pae_matrix': None,
    }

    if confidence_file is None:
        if _looks_like_plddt_bfactor(structure):
            out['source'] = 'pdb_plddt'
            out['per_residue_plddt'] = _extract_bfactor_plddt(structure)
        return out

    if not os.path.isfile(confidence_file):
        raise FileNotFoundError(f"Confidence file not found: {confidence_file}")

    with open(confidence_file, encoding='utf-8') as fh:
        data = json.load(fh)

    # Global scalars across AF3, Boltz, Chai-1
    if 'iptm' in data and data['iptm'] is not None:
        out['iptm'] = float(data['iptm'])
    elif 'protein_iptm' in data and data['protein_iptm'] is not None:
        out['iptm'] = float(data['protein_iptm'])

    if 'ptm' in data and data['ptm'] is not None:
        out['ptm'] = float(data['ptm'])

    for key in ('ranking_score', 'confidence_score', 'aggregate_score'):
        if key in data and data[key] is not None:
            out['ranking_score'] = float(data[key])
            break

    # Identify source dialect
    if 'atom_plddts' in data or 'token_chain_ids' in data or 'chain_pair_iptm' in data:
        out['source'] = 'alphafold3'
    elif 'confidence_score' in data or 'complex_plddt' in data or 'chains_ptm' in data:
        out['source'] = 'boltz'
    elif 'aggregate_score' in data or 'per_chain_ptm' in data:
        out['source'] = 'chai1'
    else:
        out['source'] = 'json'

    # Ordered list of polymer residues from structure for mapping flat token arrays
    struct_residues: List[Tuple[str, int]] = []
    for chain in structure[0]:
        for res in chain:
            if res.id[0] == ' ':
                struct_residues.append((chain.id, int(res.id[1])))

    # Per-residue pLDDT extraction
    per_res: Dict[Tuple[str, int], float] = {}
    if isinstance(data.get('per_residue_plddt'), dict):
        # Custom dict {"A:49": 92.3}
        for k, v in data['per_residue_plddt'].items():
            if ':' in str(k):
                ch, rn = str(k).split(':', 1)
                try:
                    per_res[(ch.strip(), int(rn))] = float(v)
                except ValueError:
                    pass
    elif isinstance(data.get('atom_plddts'), list) and isinstance(data.get('atom_chain_ids'), list):
        # AlphaFold 3 full_data.json
        atom_plddts = data['atom_plddts']
        atom_chains = data['atom_chain_ids']
        # Group sequentially across structure atoms if lengths match
        atoms_flat = []
        for chain in structure[0]:
            for res in chain:
                if res.id[0] == ' ':
                    for _a in res:
                        atoms_flat.append((chain.id, int(res.id[1])))
        if len(atoms_flat) == len(atom_plddts):
            buckets: Dict[Tuple[str, int], List[float]] = {}
            for key, val in zip(atoms_flat, atom_plddts):
                buckets.setdefault(key, []).append(float(val))
            per_res = {k: float(np.mean(v)) for k, v in buckets.items()}
        elif len(atom_chains) == len(atom_plddts):
            # Fallback: map per-chain means onto residues
            by_ch: Dict[str, List[float]] = {}
            for ch, val in zip(atom_chains, atom_plddts):
                by_ch.setdefault(str(ch), []).append(float(val))
            for ch, rn in struct_residues:
                if ch in by_ch:
                    per_res[(ch, rn)] = float(np.mean(by_ch[ch]))
    elif isinstance(data.get('plddt'), list) or isinstance(data.get('token_plddts'), list):
        arr = data.get('plddt', data.get('token_plddts'))
        vals = [float(x) for x in arr]
        if vals and max(vals) <= 1.001:
            vals = [x * 100.0 for x in vals]
        for (ch, rn), v in zip(struct_residues, vals):
            per_res[(ch, rn)] = v

    # Fallback to structure B-factors if JSON only had summary scalars (e.g., AF3 summary_confidences.json)
    if not per_res:
        bf = _extract_bfactor_plddt(structure)
        if bf and (_looks_like_plddt_bfactor(structure) or out['source'] in ('alphafold3', 'boltz', 'chai1')):
            per_res = bf

    out['per_residue_plddt'] = per_res

    # PAE matrix / interface PAE
    if 'pae' in data and isinstance(data['pae'], list) and data['pae']:
        try:
            pae = np.asarray(data['pae'], dtype=np.float64)
            if pae.ndim == 2 and pae.shape[0] == pae.shape[1]:
                out['pae_matrix'] = pae
                token_chains = data.get('token_chain_ids')
                if isinstance(token_chains, list) and len(token_chains) == pae.shape[0]:
                    tc = np.asarray(token_chains)
                    cross = tc[:, None] != tc[None, :]
                    if np.any(cross):
                        out['interface_pae'] = float(np.mean(pae[cross]))
                else:
                    # Off-diagonal block estimate using chain sizes from structure
                    if len(struct_residues) == pae.shape[0]:
                        tc = np.asarray([c for c, _ in struct_residues])
                        cross = tc[:, None] != tc[None, :]
                        if np.any(cross):
                            out['interface_pae'] = float(np.mean(pae[cross]))
        except Exception:
            pass
    elif 'interface_pae' in data and data['interface_pae'] is not None:
        out['interface_pae'] = float(data['interface_pae'])
    elif 'chain_pair_pae_min' in data and isinstance(data['chain_pair_pae_min'], list):
        vals = []
        mat = data['chain_pair_pae_min']
        for i, row in enumerate(mat):
            if isinstance(row, list):
                for j, v in enumerate(row):
                    if i != j and v is not None:
                        vals.append(float(v))
        if vals:
            out['interface_pae'] = float(np.mean(vals))

    return out
