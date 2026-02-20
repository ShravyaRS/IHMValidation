# -*- coding: utf-8 -*-
"""
qscore_utils.py - Pure Python Q-score computation for IHMValidation

Replaces the Chimera/MapQ dependency with jamaliki/qscore.

References:
    [1] Pintilie et al. (2020). Nat Methods 17, 328-334.
    [2] Pintilie et al. (2025). Acta Cryst. D81.
"""

import logging
import numpy as np

try:
    from qscore.q_score import calculate_q_score
    from qscore.mrc_utils import load_mrc
    from qscore.pdb_utils import get_protein_from_file_path
    HAS_QSCORE = True
except ImportError:
    HAS_QSCORE = False


SIGMA = 0.4  # EMDB standard


def floatohex(numlist):
    """Convert Q-score values to hex colors (matching VA convention).

    Replicates VA's __floatohex: maps [0,1] to a cyan-ish color scale.
    Values < 0 are colored magenta.
    """
    numlist = [-1 if i < 0 else i for i in numlist]
    rgbs = [
        [122, int(num * 255), int(num * 255)] if num >= 0
        else [255, 0, 255]
        for num in numlist
    ]
    return ['#%02X%02X%02X' % (rgb[0], rgb[1], rgb[2]) for rgb in rgbs]


def compute_qscore(cif_path: str, map_path: str) -> dict:
    """Compute per-atom and per-chain Q-scores.

    Args:
        cif_path: Path to mmCIF model file
        map_path: Path to MRC/MAP density map

    Returns:
        dict matching VA's qscore JSON structure:
        {
            '0': {
                'data': {
                    'averageqscore': float,
                    'averageqscore_color': str,
                    'chainqscore': {chain_id: {'value': float, 'color': str}},
                }
            }
        }
        Returns None if qscore package is not installed.
    """
    if not HAS_QSCORE:
        logging.warning("qscore package not installed. Skipping Q-score computation.")
        return None

    try:
        prot = get_protein_from_file_path(cif_path)
        mrc_map = load_mrc(map_path, False)
    except Exception as e:
        logging.error(f"Failed to load files for Q-score: {e}")
        return None

    atoms = prot.atom_positions[prot.atom_mask.astype(bool)]
    if len(atoms) == 0:
        logging.warning("No atoms found for Q-score computation")
        return None

    try:
        np.random.seed(42)
        q_scores = calculate_q_score(atoms, mrc_map, ref_gaussian_width=SIGMA)
    except Exception as e:
        logging.error(f"Q-score computation failed: {e}")
        return None

    # Compute per-residue Q-scores
    q_per_residue = np.zeros_like(prot.atom_mask, dtype=np.float32)
    q_per_residue[prot.atom_mask.astype(bool)] = q_scores
    atom_counts = prot.atom_mask.sum(axis=1)
    atom_counts = np.where(atom_counts == 0, 1, atom_counts)  # avoid div by zero
    q_per_residue_avg = q_per_residue.sum(axis=1) / atom_counts

    # Compute per-chain Q-scores
    chain_qscore = {}
    chain_ids = prot.chain_id if hasattr(prot, 'chain_id') else None
    chain_index = prot.chain_index if hasattr(prot, 'chain_index') else None

    if chain_ids is not None and chain_index is not None:
        unique_chains = np.unique(chain_index)
        for ci in unique_chains:
            chain_mask = chain_index == ci
            chain_q = q_per_residue_avg[chain_mask]
            avg_chain_q = round(float(np.mean(chain_q)), 3)
            cid = chain_ids[ci] if ci < len(chain_ids) else str(ci)
            color = floatohex([avg_chain_q])[0]
            chain_qscore[cid] = {'value': avg_chain_q, 'color': color}

    # Overall average
    average_qscore = round(float(np.mean(q_scores)), 3)
    average_color = floatohex([average_qscore])[0]

    result = {
        '0': {
            'data': {
                'averageqscore': average_qscore,
                'averageqscore_color': average_color,
                'chainqscore': chain_qscore,
            }
        }
    }

    logging.info(f"Q-score computed: average={average_qscore}, chains={len(chain_qscore)}")
    return result
