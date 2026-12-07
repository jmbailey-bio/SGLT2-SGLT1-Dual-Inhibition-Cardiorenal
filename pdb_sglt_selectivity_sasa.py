#!/usr/bin/env python3
"""Pillar 3: Ten-Structure Dual-Transporter (Human SGLT2-MAP17 vs. SGLT1-MAP17)
1,000-Point Fibonacci-Sphere Shrake-Rupley SASA Ablation, BLOSUM62 Selectivity
Shell Decomposition, and Mendelian FRG/GGM Variant Proximity.

Analyzes 10 structures (0 substitutions or modifications in resolved transporter coordinates vs. UniProt
P31639 SGLT2 & P13866 SGLT1) human cryo-EM complexes (2.47-3.30 A):
- All 5 Gliflozin-Bound Human SGLT2-MAP17 Complexes:
    * 8HEZ (2.80 A, 2023-11-15): Dapagliflozin (LE6, outward-open)
    * 7VSI (2.95 A, 2021-12-15): Empagliflozin (7R3, outward-open)
    * 8HG7 (3.10 A, 2023-11-15): Sotagliflozin (LFL, outward-open, dual SGLT1/2)
    * 8HDH (3.10 A, 2023-11-08): Canagliflozin (L3R, outward-open)
    * 8HIN (3.30 A, 2023-11-22): Phlorizin (LN9, inward-open intracellular vestibule)
- 2025 High-Resolution Substrate & Apo Human SGLT2-MAP17 Complexes:
    * 9KMN (2.47 A, 2025-09-03): Substrate A1EFW (inward-facing)
    * 9KKQ (2.60 A, 2025-09-03): Substrate A1EFW (occluded)
    * 9KKW (2.92 A, 2025-09-03): Apo SGLT2-MAP17 (inward-facing gating control;
      chosen over consensus-mutated SGLT1_con 7SL8 carrying 61 mutations vs. P13866)
- Human SGLT1-MAP17 Selectivity & Substrate Complexes:
    * 7WMV (3.20 A, 2022-11-16): LX2761 (1YI, selective SGLT1 inhibitor, outward-open)
    * 7YNI (3.26 A, 2023-05-31): 4D4FDG (KQC, occluded substrate)

Methodology:
- Live BLOSUM62 global pairwise alignment of UniProt P31639 (SGLT2, 672 aa) vs.
  P13866 (SGLT1, 664 aa) programmatically deriving every divergent pocket contact.
- Unified 1,000-point Fibonacci-sphere Shrake-Rupley SASA (1.40 A probe, heavy
  atoms only; retains modified canonical polymer residues if present).
- Explicit MAP17 (Chain B, Q13113) partner-chain ablation + mFab90 (H/L) check.
- Disjoint 4-region leave-one-region-out SASA partition (R1 Conserved Sugar Cage,
  R2 Alignment-Divergent Selectivity Shell, R3 Conserved Aglycone/Outer Gate,
  R4 Remaining Transporter Core) + per-residue leave-one-residue-out SASA.
- Exact static 3D heavy-atom minimum distances for all 20 curated FRG (SLC5A2) &
  GGM (SLC5A1) Mendelian coding variants from sglt_human_variants.csv.

Tracked CSV outputs:
- pdb_sglt_sasa_summary.csv
- pdb_sglt_atom_sasa.csv
- pdb_sglt_pocket_contacts.csv
- pdb_sglt_variants_distance.csv
"""

from __future__ import annotations

import gzip
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from Bio import Align
from Bio.Align import substitution_matrices
from Bio.Data.PDBData import protein_letters_3to1
from Bio.PDB import MMCIFParser

BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / ".cache"
PDB_DIR = CACHE_DIR / "pdb"
VAR_DIR = CACHE_DIR / "variants"
for d in (CACHE_DIR, PDB_DIR, VAR_DIR):
    d.mkdir(parents=True, exist_ok=True)

PROBE_R = 1.40
N_SPHERE_PTS = 1000
MODIFIED_POLYMER_RES = {"CAS", "CAF", "CME", "MSE", "SEP", "TPO", "PTR", "CSO", "OCS"}

VDW_RADII = {
    "C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "P": 1.80,
    "F": 1.47, "CL": 1.75, "BR": 1.85, "I": 1.98, "SE": 1.90,
    "NA": 2.27, "CA": 2.00, "MG": 1.73, "ZN": 1.39,
}

STRUCT_SPECS: list[dict[str, Any]] = [
    {"pdb_id": "8HEZ", "transporter": "SGLT2", "uniprot": "P31639", "lig_code": "LE6", "lig_name": "Dapagliflozin", "res_A": 2.80, "rel_date": "2023-11-15", "state": "Outward_Open_Inhibitor", "drug_role": "Selective_SGLT2_Clinical"},
    {"pdb_id": "7VSI", "transporter": "SGLT2", "uniprot": "P31639", "lig_code": "7R3", "lig_name": "Empagliflozin", "res_A": 2.95, "rel_date": "2021-12-15", "state": "Outward_Open_Inhibitor", "drug_role": "Selective_SGLT2_Clinical"},
    {"pdb_id": "8HG7", "transporter": "SGLT2", "uniprot": "P31639", "lig_code": "LFL", "lig_name": "Sotagliflozin", "res_A": 3.10, "rel_date": "2023-11-15", "state": "Outward_Open_Inhibitor", "drug_role": "Dual_SGLT1_SGLT2_Clinical"},
    {"pdb_id": "8HDH", "transporter": "SGLT2", "uniprot": "P31639", "lig_code": "L3R", "lig_name": "Canagliflozin", "res_A": 3.10, "rel_date": "2023-11-08", "state": "Outward_Open_Inhibitor", "drug_role": "ModSel_SGLT2_Clinical"},
    {"pdb_id": "8HIN", "transporter": "SGLT2", "uniprot": "P31639", "lig_code": "LN9", "lig_name": "Phlorizin", "res_A": 3.30, "rel_date": "2023-11-22", "state": "Inward_Open_Inhibitor", "drug_role": "Natural_Dual_Tool"},
    {"pdb_id": "9KMN", "transporter": "SGLT2", "uniprot": "P31639", "lig_code": "A1EFW", "lig_name": "α-4FDG (Inward)", "res_A": 2.47, "rel_date": "2025-09-03", "state": "Inward_Facing_Substrate", "drug_role": "Substrate_2025_HighRes"},
    {"pdb_id": "9KKQ", "transporter": "SGLT2", "uniprot": "P31639", "lig_code": "A1EFW", "lig_name": "α-4FDG (Occluded)", "res_A": 2.60, "rel_date": "2025-09-03", "state": "Occluded_Substrate", "drug_role": "Substrate_2025_HighRes"},
    {"pdb_id": "9KKW", "transporter": "SGLT2", "uniprot": "P31639", "lig_code": "", "lig_name": "Apo (Inward-Facing)", "res_A": 2.92, "rel_date": "2025-09-03", "state": "Inward_Facing_Apo", "drug_role": "Apo_Gating_Control"},
    {"pdb_id": "7WMV", "transporter": "SGLT1", "uniprot": "P13866", "lig_code": "1YI", "lig_name": "LX2761", "res_A": 3.20, "rel_date": "2022-11-16", "state": "Outward_Open_Inhibitor", "drug_role": "Selective_SGLT1_Tool"},
    {"pdb_id": "7YNI", "transporter": "SGLT1", "uniprot": "P13866", "lig_code": "KQC", "lig_name": "β-4FDG (Occluded)", "res_A": 3.26, "rel_date": "2023-05-31", "state": "Occluded_Substrate", "drug_role": "Substrate_SGLT1"},
]


def fibonacci_sphere(n: int) -> np.ndarray:
    idx = np.arange(n, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / n)
    theta = np.pi * (1.0 + 5.0 ** 0.5) * idx
    return np.column_stack((np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)))


SPHERE_PTS = fibonacci_sphere(N_SPHERE_PTS)


def atom_radius(elem: str) -> float:
    return VDW_RADII.get((elem or "C").strip().upper(), 1.70)


def compute_ligand_sasa(
    lig_xyz: np.ndarray, lig_rad: np.ndarray, env_xyz: np.ndarray | None = None, env_rad: np.ndarray | None = None
) -> np.ndarray:
    """Exact 1,000-point Shrake-Rupley SASA (A^2) per ligand heavy atom."""
    n_lig = len(lig_xyz)
    if env_xyz is not None and len(env_xyz) > 0:
        all_xyz = np.vstack([lig_xyz, env_xyz])
        all_rad = np.concatenate([lig_rad, env_rad]) + PROBE_R
    else:
        all_xyz = lig_xyz
        all_rad = lig_rad + PROBE_R

    l_min = lig_xyz.min(axis=0) - 8.0
    l_max = lig_xyz.max(axis=0) + 8.0
    if len(all_xyz) > n_lig:
        keep_env = np.all((all_xyz[n_lig:] >= l_min) & (all_xyz[n_lig:] <= l_max), axis=1)
        all_xyz = np.vstack([lig_xyz, all_xyz[n_lig:][keep_env]])
        all_rad = np.concatenate([all_rad[:n_lig], all_rad[n_lig:][keep_env]])

    sasa = np.zeros(n_lig, dtype=np.float64)
    for i in range(n_lig):
        ri = lig_rad[i] + PROBE_R
        ci = lig_xyz[i]
        dists = np.linalg.norm(all_xyz - ci, axis=1)
        nbr_mask = (dists > 1e-6) & (dists < ri + all_rad)
        nbr_xyz = all_xyz[nbr_mask]
        nbr_r2 = (all_rad[nbr_mask]) ** 2
        if len(nbr_xyz) == 0:
            sasa[i] = 4.0 * math.pi * (ri ** 2)
            continue
        pts = ci + ri * SPHERE_PTS
        diff = pts[:, None, :] - nbr_xyz[None, :, :]
        d2 = np.sum(diff * diff, axis=2)
        exposed = ~np.any(d2 < nbr_r2[None, :], axis=1)
        sasa[i] = 4.0 * math.pi * (ri ** 2) * (float(np.sum(exposed)) / N_SPHERE_PTS)
    return sasa


def ensure_mmcif(pdb_id: str) -> Path:
    p = PDB_DIR / f"{pdb_id}.cif"
    if not p.exists():
        r = requests.get(f"https://files.rcsb.org/download/{pdb_id}.cif.gz", timeout=60)
        r.raise_for_status()
        p.write_bytes(gzip.decompress(r.content))
    return p


def load_uniprot_fasta(up_id: str) -> str:
    fp = VAR_DIR / f"uniprot_{up_id}.fasta"
    if not fp.exists():
        r = requests.get(f"https://rest.uniprot.org/uniprotkb/{up_id}.fasta", timeout=30)
        r.raise_for_status()
        fp.write_text(r.text, encoding="utf-8")
    return "".join(l.strip() for l in fp.read_text(encoding="utf-8").splitlines() if not l.startswith(">"))


def align_sglt2_sglt1(seq2: str, seq1: str) -> tuple[dict[int, tuple[int, str]], dict[int, tuple[int, str]], dict[str, Any]]:
    aligner = Align.PairwiseAligner()
    aligner.mode = "global"
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score = -10.0
    aligner.extend_gap_score = -0.5
    aln = aligner.align(seq2, seq1)[0]
    s2_to_s1: dict[int, tuple[int, str]] = {}
    s1_to_s2: dict[int, tuple[int, str]] = {}
    ident = 0
    aligned_n = 0
    for (b2, e2), (b1, e1) in zip(aln.aligned[0], aln.aligned[1]):
        for i in range(e2 - b2):
            p2, p1 = b2 + i + 1, b1 + i + 1
            s2_to_s1[p2] = (p1, seq1[p1 - 1])
            s1_to_s2[p1] = (p2, seq2[p2 - 1])
            aligned_n += 1
            if seq2[p2 - 1] == seq1[p1 - 1]:
                ident += 1
    meta = {
        "blosum62_score": float(aln.score),
        "aligned_columns": aligned_n,
        "identical_columns": ident,
        "identity_pct": round(100.0 * ident / aligned_n, 2),
    }
    return s2_to_s1, s1_to_s2, meta


def main() -> None:
    seq_s2 = load_uniprot_fasta("P31639")
    seq_s1 = load_uniprot_fasta("P13866")
    seq_map17 = load_uniprot_fasta("Q13113")
    assert len(seq_s2) == 672 and len(seq_s1) == 664 and len(seq_map17) == 114

    s2_to_s1, s1_to_s2, aln_meta = align_sglt2_sglt1(seq_s2, seq_s1)
    print(f"[PASS] Live BLOSUM62 alignment SGLT2 (P31639) vs SGLT1 (P13866): score={aln_meta['blosum62_score']:.1f}, identity={aln_meta['identical_columns']}/{aln_meta['aligned_columns']} ({aln_meta['identity_pct']}%)")

    parser = MMCIFParser(QUIET=True)
    var_df = pd.read_csv(BASE_DIR / "sglt_human_variants.csv")

    # Pre-load all 10 structures and audit every polymer chain vs UniProt
    loaded: dict[str, dict[str, Any]] = {}
    for spec in STRUCT_SPECS:
        pid = spec["pdb_id"]
        trans = spec["transporter"]
        seq_t = seq_s2 if trans == "SGLT2" else seq_s1
        st = parser.get_structure(pid, str(ensure_mmcif(pid)))
        model = st[0]
        all_prot_atoms = []  # (chain, resnum, resname, aname, xyz, rad)
        muts_a: set[str] = set()
        muts_b: set[str] = set()
        mod_res: set[str] = set()
        resolved_a: set[int] = set()
        resolved_b: set[int] = set()

        for ch in model:
            for res in ch:
                rn = res.resname.strip()
                pos = int(res.id[1])
                is_std = (res.id[0] == " ")
                is_mod = (res.id[0] != " ") and (rn in MODIFIED_POLYMER_RES)
                if not (is_std or is_mod):
                    continue
                if ch.id == "A":
                    resolved_a.add(pos)
                    if is_std and 1 <= pos <= len(seq_t):
                        aa1 = protein_letters_3to1.get(rn, "?")
                        if aa1 != seq_t[pos - 1]:
                            muts_a.add(f"{seq_t[pos-1]}{pos}{aa1}")
                elif ch.id == "B":
                    resolved_b.add(pos)
                    if is_std and 1 <= pos <= len(seq_map17):
                        aa1 = protein_letters_3to1.get(rn, "?")
                        if aa1 != seq_map17[pos - 1]:
                            muts_b.add(f"{seq_map17[pos-1]}{pos}{aa1}")
                if is_mod:
                    mod_res.add(f"{ch.id}:{rn}{pos}")
                for a in res:
                    el = (a.element or "C").strip().upper()
                    if el == "H":
                        continue
                    all_prot_atoms.append((ch.id, pos, rn, a.get_name(), np.array(a.coord, dtype=np.float64), atom_radius(el)))

        # Extract ligand heavy atoms if liganded
        lig_atoms = []
        if spec["lig_code"]:
            lres = [r for r in model["A"] if r.id[0] != " " and r.resname.strip() == spec["lig_code"]][0]
            for a in lres:
                el = (a.element or "C").strip().upper()
                if el == "H":
                    continue
                lig_atoms.append((a.get_name(), el, np.array(a.coord, dtype=np.float64), atom_radius(el)))

        assert not muts_a, f"Unexpected transporter mutation in {pid}: {muts_a}"
        assert not muts_b, f"Unexpected MAP17 mutation in {pid}: {muts_b}"
        assert not mod_res, f"Unexpected modified polymer residue in {pid}: {mod_res}"
        cif = parser._mmcif_dict
        seqres = {chain: seq.replace("\n", "") for chain, seq in zip(
            cif["_entity_poly.pdbx_strand_id"], cif["_entity_poly.pdbx_seq_one_letter_code_can"])}
        tag = seqres["A"][:-len(seq_t)] if seqres["A"].endswith(seq_t) else ""
        b_seq = seqres["B"]
        differences = [f"{ref}{i}{dep}" for i, (ref, dep) in enumerate(zip(seq_map17, b_seq), 1) if ref != dep]
        assert all(int(change[1:-1]) not in resolved_b for change in differences)
        construct_audit = {
            "seqres_transporter_length": len(seqres["A"]), "transporter_n_terminal_tag": tag,
            "seqres_map17_range": f"1–{len(b_seq)}", "seqres_map17_substitutions": ";".join(differences),
            "fab_unk_residues": sum(r.resname == "UNK" for ch in model if ch.id in ("H", "L") for r in ch),
        }
        loaded[pid] = {
            "spec": spec, "construct_audit": construct_audit,
            "model": model,
            "all_prot_atoms": all_prot_atoms,
            "lig_atoms": lig_atoms,
            "muts_a": sorted(muts_a),
            "muts_b": sorted(muts_b),
            "mod_res": sorted(mod_res),
            "n_res_a": len(resolved_a),
            "n_res_b": len(resolved_b),
            "chains": [c.id for c in model],
        }
    print(f"[PASS] Audited resolved coordinates in all 10 SGLT2-MAP17 & SGLT1-MAP17 cryo-EM structures (0 point mutations, 0 modified polymer residues)")

    # Derive R2 divergent selectivity shell 100% programmatically from live BLOSUM62 + <=4.5 A pocket contacts!
    s2_divergent_pocket: set[int] = set()
    s1_divergent_pocket: set[int] = set()
    for pid, obj in loaded.items():
        if not obj["lig_atoms"]:
            continue
        trans = obj["spec"]["transporter"]
        lxyz = np.array([x[2] for x in obj["lig_atoms"]], dtype=np.float64)
        by_res: dict[int, list[np.ndarray]] = {}
        for ch, pos, rn, an, xyz, rad in obj["all_prot_atoms"]:
            if ch == "A":
                by_res.setdefault(pos, []).append(xyz)
        for pos, coords in by_res.items():
            dmin = float(np.min(np.linalg.norm(np.array(coords)[:, None, :] - lxyz[None, :, :], axis=2)))
            if dmin <= 4.5:
                if trans == "SGLT2" and pos in s2_to_s1:
                    p1, aa1 = s2_to_s1[pos]
                    if seq_s2[pos - 1] != aa1:
                        s2_divergent_pocket.add(pos)
                        s1_divergent_pocket.add(p1)
                elif trans == "SGLT1" and pos in s1_to_s2:
                    p2, aa2 = s1_to_s2[pos]
                    if seq_s1[pos - 1] != aa2:
                        s1_divergent_pocket.add(pos)
                        s2_divergent_pocket.add(p2)

    # Disjoint 4-region partition (R1 Conserved Sugar Cage, R2 Programmatic Divergent Selectivity Shell, R3 Conserved Aglycone/Outer Gate, R4 Core)
    R1_S2 = {75, 80, 99, 290, 291, 321, 457}
    R1_S1 = {s2_to_s1[p][0] for p in R1_S2}
    R2_S2 = set(s2_divergent_pocket)
    R2_S1 = set(s1_divergent_pocket)
    R3_S2 = {79, 83, 84, 87, 98, 102, 153, 273, 274, 289, 453, 454, 456, 525, 526} - R1_S2 - R2_S2
    R3_S1 = {s2_to_s1[p][0] for p in R3_S2 if p in s2_to_s1} - R1_S1 - R2_S1

    assert not (R1_S2 & R2_S2) and not (R1_S2 & R3_S2) and not (R2_S2 & R3_S2)
    assert not (R1_S1 & R2_S1) and not (R1_S1 & R3_S1) and not (R2_S1 & R3_S1)
    print(f"[PASS] Programmatic R2 Divergent Selectivity Shell ({len(R2_S2)} positions):")
    for p2 in sorted(R2_S2):
        p1, aa1 = s2_to_s1[p2]
        print(f"       SGLT2 {seq_s2[p2-1]}{p2} <-> SGLT1 {aa1}{p1}")

    def assign_region(trans: str, ch: str, pos: int) -> str:
        if ch != "A":
            return "Partner_MAP17_or_Fab"
        if trans == "SGLT2":
            if pos in R1_S2: return "R1_SugarCage_Conserved"
            if pos in R2_S2: return "R2_Divergent_SelectivityShell"
            if pos in R3_S2: return "R3_Aglycone_OuterGate"
            return "R4_Remaining_Core"
        else:
            if pos in R1_S1: return "R1_SugarCage_Conserved"
            if pos in R2_S1: return "R2_Divergent_SelectivityShell"
            if pos in R3_S1: return "R3_Aglycone_OuterGate"
            return "R4_Remaining_Core"

    # Compute 1,000-pt Shrake-Rupley SASA, MAP17 ablation, disjoint 4-region LOO, and per-residue LOO
    summary_rows = []
    atom_rows = []
    contact_rows = []

    for spec in STRUCT_SPECS:
        pid = spec["pdb_id"]
        trans = spec["transporter"]
        obj = loaded[pid]
        if not obj["lig_atoms"]:
            # Apo control row (9KKW): record structural audit metadata + pocket gating distance (Phe98-Phe453)
            ca_pos = {pos: xyz for ch, pos, rn, an, xyz, rad in obj["all_prot_atoms"] if ch == "A" and an == "CA"}
            gate_dist = float(np.linalg.norm(ca_pos[98] - ca_pos[453])) if (98 in ca_pos and 453 in ca_pos) else np.nan
            summary_rows.append({
                "pdb_id": pid, "transporter": trans, "uniprot_id": spec["uniprot"],
                "lig_code": "APO", "lig_name": spec["lig_name"], "res_A": spec["res_A"],
                "rel_date": spec["rel_date"], "state": spec["state"], "drug_role": spec["drug_role"],
                "chains_present": ";".join(obj["chains"]), "n_res_transporter": obj["n_res_a"], "n_res_map17": obj["n_res_b"],
                **obj["construct_audit"], "n_resolved_substitutions": len(obj["muts_a"]) + len(obj["muts_b"]), "n_resolved_modified_res": len(obj["mod_res"]), "n_lig_heavy_atoms": 0,
                "free_sasa_A2": np.nan, "bound_sasa_complex_A2": np.nan, "buried_pct_complex": np.nan,
                "buried_pct_transporter_only": np.nan, "delta_map17_ablation_pct": np.nan,
                "delta_fab_ablation_pct": np.nan,
                "loo_R1_sugar_cage_A2": np.nan, "loo_R2_divergent_shell_A2": np.nan,
                "loo_R3_aglycone_gate_A2": np.nan, "loo_R4_remaining_core_A2": np.nan,
                "n_contacts_4p5A": 0, "n_divergent_contacts_4p5A": 0,
                "gate_F98_F453_CA_A": round(gate_dist, 3),
                "blosum62_identity_pct": aln_meta["identity_pct"],
            })
            continue

        l_names = [x[0] for x in obj["lig_atoms"]]
        l_elems = [x[1] for x in obj["lig_atoms"]]
        l_xyz = np.array([x[2] for x in obj["lig_atoms"]], dtype=np.float64)
        l_rad = np.array([x[3] for x in obj["lig_atoms"]], dtype=np.float64)

        all_atoms = obj["all_prot_atoms"]
        # Full complex (SGLT + MAP17 + Fab if present), SGLT+MAP17 only, and SGLT monomer only
        full_xyz = np.array([x[4] for x in all_atoms], dtype=np.float64)
        full_rad = np.array([x[5] for x in all_atoms], dtype=np.float64)

        ab_atoms = [x for x in all_atoms if x[0] in ("A", "B")]
        ab_xyz = np.array([x[4] for x in ab_atoms], dtype=np.float64)
        ab_rad = np.array([x[5] for x in ab_atoms], dtype=np.float64)

        a_atoms = [x for x in all_atoms if x[0] == "A"]
        a_xyz = np.array([x[4] for x in a_atoms], dtype=np.float64)
        a_rad = np.array([x[5] for x in a_atoms], dtype=np.float64)

        sasa_free = compute_ligand_sasa(l_xyz, l_rad)
        sasa_full = compute_ligand_sasa(l_xyz, l_rad, full_xyz, full_rad)
        sasa_ab = compute_ligand_sasa(l_xyz, l_rad, ab_xyz, ab_rad)
        sasa_a = compute_ligand_sasa(l_xyz, l_rad, a_xyz, a_rad)

        tot_free = float(sasa_free.sum())
        tot_full = float(sasa_full.sum())
        tot_ab = float(sasa_ab.sum())
        tot_a = float(sasa_a.sum())

        bur_full = (1.0 - tot_full / tot_free) * 100.0
        bur_ab = (1.0 - tot_ab / tot_free) * 100.0
        bur_a = (1.0 - tot_a / tot_free) * 100.0
        delta_map17 = bur_ab - bur_a
        delta_fab = bur_full - bur_ab

        # Per-atom SASA CSV
        for an, el, sf, sb in zip(l_names, l_elems, sasa_free, sasa_ab):
            atom_rows.append({
                "pdb_id": pid, "transporter": trans, "lig_code": spec["lig_code"], "lig_name": spec["lig_name"],
                "atom_name": an, "element": el,
                "free_sasa_A2": round(float(sf), 4),
                "bound_sasa_A2": round(float(sb), 4),
                "buried_sasa_A2": round(float(sf - sb), 4),
                "buried_pct": round(float((1.0 - sb / sf) * 100.0) if sf > 1e-6 else 0.0, 2),
            })

        # Disjoint 4-region leave-one-region-out SASA (on SGLT+MAP17 complex)
        reg_deltas: dict[str, float] = {}
        for rname in ("R1_SugarCage_Conserved", "R2_Divergent_SelectivityShell", "R3_Aglycone_OuterGate", "R4_Remaining_Core"):
            keep_atoms = [x for x in ab_atoms if assign_region(trans, x[0], x[1]) != rname]
            k_xyz = np.array([x[4] for x in keep_atoms], dtype=np.float64)
            k_rad = np.array([x[5] for x in keep_atoms], dtype=np.float64)
            s_wo = float(compute_ligand_sasa(l_xyz, l_rad, k_xyz, k_rad).sum())
            reg_deltas[rname] = round(s_wo - tot_ab, 3)

        # All R2 residues and neighbors within the 6.5 Å water-probe reach for exact leave-one-residue-out delta SASA
        res_groups: dict[tuple[str, int, str], list[np.ndarray]] = {}
        for ch, pos, rn, an, xyz, rad in ab_atoms:
            res_groups.setdefault((ch, pos, rn), []).append(xyz)

        n_c45 = 0
        n_div45 = 0
        for (ch, pos, rn), coords in sorted(res_groups.items()):
            dmin = float(np.min(np.linalg.norm(np.array(coords)[:, None, :] - l_xyz[None, :, :], axis=2)))
            direct = dmin <= 4.5
            in_shell = ch == "A" and pos in (R2_S2 if trans == "SGLT2" else R2_S1)
            if in_shell or dmin <= 6.5:
                n_c45 += int(direct)
                keep_wo = [x for x in ab_atoms if not (x[0] == ch and x[1] == pos)]
                kw_xyz = np.array([x[4] for x in keep_wo], dtype=np.float64)
                kw_rad = np.array([x[5] for x in keep_wo], dtype=np.float64)
                d_sasa = float(compute_ligand_sasa(l_xyz, l_rad, kw_xyz, kw_rad).sum()) - tot_ab

                if ch == "A" and trans == "SGLT2":
                    aa_self = seq_s2[pos - 1]
                    p_oth, aa_oth = s2_to_s1.get(pos, (None, "-"))
                    is_div = (aa_self != aa_oth)
                    oth_lbl = f"SGLT1:{aa_oth}{p_oth}" if p_oth else "UNALIGNED"
                elif ch == "A" and trans == "SGLT1":
                    aa_self = seq_s1[pos - 1]
                    p_oth, aa_oth = s1_to_s2.get(pos, (None, "-"))
                    is_div = (aa_self != aa_oth)
                    oth_lbl = f"SGLT2:{aa_oth}{p_oth}" if p_oth else "UNALIGNED"
                else:
                    aa_self, is_div, oth_lbl = "?", False, "MAP17"

                if is_div and direct:
                    n_div45 += 1
                contact_rows.append({
                    "pdb_id": pid, "transporter": trans, "lig_code": spec["lig_code"], "lig_name": spec["lig_name"],
                    "chain": ch, "residue_num": pos, "resname": rn, "aa1": aa_self,
                    "ortholog_residue": oth_lbl, "is_divergent_sglt2_vs_sglt1": is_div,
                    "region": assign_region(trans, ch, pos), "direct_contact_4p5A": direct,
                    "min_heavy_atom_dist_A": round(dmin, 3),
                    "loo_delta_sasa_A2": round(d_sasa, 3),
                })

        # Pocket gate distance (SGLT2 Phe98-Phe453 CA, or SGLT1 Phe101-Phe453 CA)
        ca_pos = {pos: xyz for ch, pos, rn, an, xyz, rad in a_atoms if an == "CA"}
        g1 = 98 if trans == "SGLT2" else 101
        gate_dist = float(np.linalg.norm(ca_pos[g1] - ca_pos[453])) if (g1 in ca_pos and 453 in ca_pos) else np.nan

        summary_rows.append({
            "pdb_id": pid, "transporter": trans, "uniprot_id": spec["uniprot"],
            "lig_code": spec["lig_code"], "lig_name": spec["lig_name"], "res_A": spec["res_A"],
            "rel_date": spec["rel_date"], "state": spec["state"], "drug_role": spec["drug_role"],
            "chains_present": ";".join(obj["chains"]), "n_res_transporter": obj["n_res_a"], "n_res_map17": obj["n_res_b"],
            **obj["construct_audit"], "n_resolved_substitutions": len(obj["muts_a"]) + len(obj["muts_b"]), "n_resolved_modified_res": len(obj["mod_res"]), "n_lig_heavy_atoms": len(l_xyz),
            "free_sasa_A2": round(tot_free, 2), "bound_sasa_complex_A2": round(tot_ab, 2),
            "buried_pct_complex": round(bur_ab, 2), "buried_pct_transporter_only": round(bur_a, 2),
            "delta_map17_ablation_pct": round(delta_map17, 4), "delta_fab_ablation_pct": round(delta_fab, 4),
            "loo_R1_sugar_cage_A2": reg_deltas["R1_SugarCage_Conserved"],
            "loo_R2_divergent_shell_A2": reg_deltas["R2_Divergent_SelectivityShell"],
            "loo_R3_aglycone_gate_A2": reg_deltas["R3_Aglycone_OuterGate"],
            "loo_R4_remaining_core_A2": reg_deltas["R4_Remaining_Core"],
            "n_contacts_4p5A": n_c45, "n_divergent_contacts_4p5A": n_div45,
            "gate_F98_F453_CA_A": round(gate_dist, 3),
            "blosum62_identity_pct": aln_meta["identity_pct"],
        })

    sum_df = pd.DataFrame(summary_rows)
    sum_df.to_csv(BASE_DIR / "pdb_sglt_sasa_summary.csv", index=False)
    pd.DataFrame(atom_rows).to_csv(BASE_DIR / "pdb_sglt_atom_sasa.csv", index=False)
    con_df = pd.DataFrame(contact_rows)
    con_df.to_csv(BASE_DIR / "pdb_sglt_pocket_contacts.csv", index=False)

    # Static 3D heavy-atom minimum distances for all 20 curated FRG (SLC5A2) & GGM (SLC5A1) variants
    vdist_rows = []
    for _, vrow in var_df.iterrows():
        gene = str(vrow["gene"])
        var_trans = "SGLT2" if gene == "SLC5A2" else "SGLT1"
        pos = int(vrow["residue_pos"])
        for spec in STRUCT_SPECS:
            pid = spec["pdb_id"]
            if not loaded[pid]["lig_atoms"]:
                continue
            st_trans = spec["transporter"]
            if st_trans == var_trans:
                mapped_pos = pos
                is_native_isoform = True
            elif var_trans == "SGLT2" and pos in s2_to_s1:
                mapped_pos = s2_to_s1[pos][0]
                is_native_isoform = False
            elif var_trans == "SGLT1" and pos in s1_to_s2:
                mapped_pos = s1_to_s2[pos][0]
                is_native_isoform = False
            else:
                mapped_pos = None
                is_native_isoform = False

            dmin = float("nan")
            resolved = False
            if mapped_pos is not None:
                rcoords = [x[4] for x in loaded[pid]["all_prot_atoms"] if x[0] == "A" and x[1] == mapped_pos]
                if rcoords:
                    resolved = True
                    lxyz = np.array([x[2] for x in loaded[pid]["lig_atoms"]], dtype=np.float64)
                    dmin = float(np.min(np.linalg.norm(np.array(rcoords)[:, None, :] - lxyz[None, :, :], axis=2)))
            vdist_rows.append({
                "gene": gene,
                "variant": vrow["variant"],
                "residue_pos": pos,
                "clinvar_significance": vrow["clinvar_significance"],
                "phenotype_class": vrow["phenotype_class"],
                "pdb_id": pid,
                "structure_transporter": st_trans,
                "lig_code": spec["lig_code"],
                "lig_name": spec["lig_name"],
                "is_native_isoform": is_native_isoform,
                "mapped_structure_pos": mapped_pos if mapped_pos is not None else np.nan,
                "residue_resolved": resolved,
                "min_heavy_atom_dist_A": round(dmin, 3) if math.isfinite(dmin) else np.nan,
                "direct_contact_4p5A": bool(math.isfinite(dmin) and dmin <= 4.5),
            })
    vd_df = pd.DataFrame(vdist_rows)
    vd_df.to_csv(BASE_DIR / "pdb_sglt_variants_distance.csv", index=False)

    print("\n--- 10-Structure SGLT2/SGLT1 Shrake-Rupley SASA Summary ---")
    print(sum_df[["pdb_id", "transporter", "lig_name", "res_A", "buried_pct_complex", "delta_map17_ablation_pct", "loo_R1_sugar_cage_A2", "loo_R2_divergent_shell_A2", "loo_R3_aglycone_gate_A2", "loo_R4_remaining_core_A2", "n_divergent_contacts_4p5A", "gate_F98_F453_CA_A"]].to_string(index=False))

    print("\n--- Direct Variant Contacts (<= 4.5 A in Native Isoform) ---")
    nat_hit = vd_df[vd_df["is_native_isoform"] & vd_df["direct_contact_4p5A"]]
    print(nat_hit[["gene", "variant", "clinvar_significance", "pdb_id", "lig_name", "min_heavy_atom_dist_A"]].to_string(index=False))


if __name__ == "__main__":
    main()
