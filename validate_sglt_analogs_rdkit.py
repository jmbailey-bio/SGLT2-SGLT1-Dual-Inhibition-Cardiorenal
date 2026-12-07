#!/usr/bin/env python3
"""Pillar 4: RCSB CCD 3D-Stereo Verification (5-6 Chiral Sugar Centers) &
Dual-Transporter Rigid Cryo-EM Analog Screening (8HG7 Dual SGLT1/SGLT2
Sotagliflozin vs. 8HEZ Selective SGLT2 Dapagliflozin + Cross-Transporter SGLT1).

Executes:
1. Exact 3D molecular reconstruction of all 8 unique cryo-EM ligands from
   official RCSB CCD CIF bond graphs + cryo-EM heavy-atom coordinates:
   LE6 (8HEZ dapagliflozin, 5 chiral), 7R3 (7VSI empagliflozin, 6 chiral),
   LFL (8HG7 sotagliflozin, 5 chiral), L3R (8HDH canagliflozin, 5 chiral),
   LN9 (8HIN phlorizin, 5 chiral), A1EFW (9KMN/9KKQ substrate, 5 chiral),
   1YI (7WMV SGLT1 LX2761, 5 chiral), KQC (7YNI SGLT1 4D4FDG, 5 chiral).
   Verifies 100% canonical isomeric SMILES / atom-mapped CIP graph isomorphism!
2. Embedded stereochemical negative-control unit tests:
   - Full mirror-image enantiomer rejection (all 5-6 chiral centers inverted)
   - Single-epimer rejection: C1 alpha-anomer, C4 beta-D-galactoside epimer,
     and 7R3 (3R)-THF distal epimer
   - Alpha/beta anomer distinction between cryo-EM substrates A1EFW & KQC
3. Multi-seed ([42, 7, 13, 99, 2026]) core-constrained ETKDGv3 + tethered MMFF94
   3D screening across 6 zero-alert (PAINS=0, Brenk=0, Ro5=0) in-silico hypotheses
   (Series A: 8HG7 LFL dual scaffold SGLT-OPT-1..3; Series B: 8HEZ LE6 selective
   scaffold SGLT-OPT-4..6) and 5 intact-stereochemistry steric rejection probes
   (SGLT-REJ-1..5), asserting AssignStereochemistryFrom3D canonical isomeric SMILES
   preservation on EVERY seed of ALL 11 compounds.
4. Both same-transporter active controls (8HEZ/8HG7, 7VSI, 8HDH) AND cross-transporter
   SGLT1 controls (7WMV outward-open LX2761, 7YNI occluded 4D4FDG) superposed via
   BLOSUM62-aligned transmembrane C-alpha atoms. Unscreened CCD reference rows retain
   passed_3d_screen = NaN.

Tracked CSV output:
- sglt_analog_candidates.csv
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from Bio import Align
from Bio.Align import substitution_matrices
from Bio.PDB import MMCIFParser, Superimposer
from rdkit import Chem
from rdkit.Chem import (
    AllChem,
    Crippen,
    Descriptors,
    FilterCatalog,
    QED,
    rdCIPLabeler,
    rdFMCS,
    rdMolDescriptors,
)

BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / ".cache"
CCD_DIR = CACHE_DIR / "ccd"
PDB_DIR = CACHE_DIR / "pdb"
VAR_DIR = CACHE_DIR / "variants"
for d in (CACHE_DIR, CCD_DIR, PDB_DIR, VAR_DIR):
    d.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 7, 13, 99, 2026]
CLASH_CUTOFF_A = 2.20

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "SGLT2-SGLT1-RDKit-Screen/1.0 (academic)"})

PAINS_P = FilterCatalog.FilterCatalogParams()
PAINS_P.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
PAINS_CAT = FilterCatalog.FilterCatalog(PAINS_P)

BRENK_P = FilterCatalog.FilterCatalogParams()
BRENK_P.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
BRENK_CAT = FilterCatalog.FilterCatalog(BRENK_P)

# All 8 unique RCSB CCD cryo-EM ligands in our 10-structure SGLT2/SGLT1 panel
CCD_BENCHMARKS = [
    ("LFL", "Sotagliflozin (8HG7 Parent)", "8HG7", "A", "SGLT2_Outward_Dual", "Clinical_Dual_SGLT1_SGLT2"),
    ("LE6", "Dapagliflozin (8HEZ Parent)", "8HEZ", "A", "SGLT2_Outward_Sel", "Clinical_Selective_SGLT2"),
    ("7R3", "Empagliflozin (7VSI Benchmark)", "7VSI", "A", "SGLT2_Outward_Sel", "Clinical_Selective_SGLT2"),
    ("L3R", "Canagliflozin (8HDH Benchmark)", "8HDH", "A", "SGLT2_Outward_ModSel", "Clinical_ModSel_SGLT2"),
    ("LN9", "Phlorizin (8HIN Benchmark)", "8HIN", "A", "SGLT2_Inward_Vestibule", "Natural_Dual_Tool"),
    ("1YI", "LX2761 (7WMV SGLT1 Benchmark)", "7WMV", "A", "SGLT1_Outward_Sel", "Selective_SGLT1_Tool"),
    ("A1EFW", "4F-Alpha-Glc (9KMN/9KKQ Substrate)", "9KMN", "A", "SGLT2_Inward_Substrate", "Substrate_2025_HighRes"),
    ("KQC", "4D4FDG (7YNI SGLT1 Substrate)", "7YNI", "A", "SGLT1_Occluded_Substrate", "Substrate_SGLT1"),
]

# Six clash-free, PAINS=0, Brenk=0, Ro5=0 in-silico hypotheses (Series A: 8HG7 LFL; Series B: 8HEZ LE6)
OPT_CANDIDATES = [
    {
        "compound_id": "SGLT-OPT-1",
        "series": "Series_A_8HG7_Dual_Sotagliflozin",
        "parent_ccd": "LFL",
        "target_pdb": "8HG7",
        "target_chain": "A",
        "pocket_class": "SGLT2_Outward_Dual",
        "role": "InSilico_Dual_PyridylEthoxy",
        "edit_summary": "Distal 4-EtO-Ph -> 6-EtO-pyridin-3-yl (cLogP -0.60; keeps C6-SMe dual warhead)",
        "smiles": "CCOc1ccc(cn1)Cc2cc(ccc2Cl)[C@H]3[C@@H]([C@H]([C@@H]([C@H](O3)SC)O)O)O",
        "highlight_smarts": "CCOc1ccc(cn1)",
    },
    {
        "compound_id": "SGLT-OPT-2",
        "series": "Series_A_8HG7_Dual_Sotagliflozin",
        "parent_ccd": "LFL",
        "target_pdb": "8HG7",
        "target_chain": "A",
        "pocket_class": "SGLT2_Outward_Dual",
        "role": "InSilico_Dual_PyridylMethoxy",
        "edit_summary": "Distal 4-EtO-Ph -> 6-MeO-pyridin-3-yl (compact tail; cLogP -0.99; QED +0.033)",
        "smiles": "COc1ccc(cn1)Cc2cc(ccc2Cl)[C@H]3[C@@H]([C@H]([C@@H]([C@H](O3)SC)O)O)O",
        "highlight_smarts": "COc1ccc(cn1)",
    },
    {
        "compound_id": "SGLT-OPT-3",
        "series": "Series_A_8HG7_Dual_Sotagliflozin",
        "parent_ccd": "LFL",
        "target_pdb": "8HG7",
        "target_chain": "A",
        "pocket_class": "SGLT2_Outward_Dual",
        "role": "InSilico_Dual_Hydroxyethoxy",
        "edit_summary": "Distal 4-EtO -> 4-(2-HO-EtO) polar exit vector (cLogP -1.02; TPSA +20.2 A^2)",
        "smiles": "OCCOc1ccc(cc1)Cc2cc(ccc2Cl)[C@H]3[C@@H]([C@H]([C@@H]([C@H](O3)SC)O)O)O",
        "highlight_smarts": "OCCOc1ccc(cc1)",
    },
    {
        "compound_id": "SGLT-OPT-4",
        "series": "Series_B_Selective_SGLT2",
        "parent_ccd": "LE6",
        "target_pdb": "8HEZ",
        "target_chain": "A",
        "pocket_class": "SGLT2_Outward_Sel",
        "role": "InSilico_Sel_PyridylEthoxy",
        "edit_summary": "Distal 4-EtO-Ph -> 6-EtO-pyridin-3-yl (CH->N bioisostere; cLogP -0.60)",
        "smiles": "CCOc1ccc(cn1)Cc2cc(ccc2Cl)[C@H]3[C@@H]([C@H]([C@@H]([C@H](O3)CO)O)O)O",
        "highlight_smarts": "CCOc1ccc(cn1)",
    },
    {
        "compound_id": "SGLT-OPT-5",
        "series": "Series_B_Selective_SGLT2",
        "parent_ccd": "LE6",
        "target_pdb": "8HEZ",
        "target_chain": "A",
        "pocket_class": "SGLT2_Outward_Sel",
        "role": "InSilico_Sel_PyrimidylEthoxy",
        "edit_summary": "Distal 4-EtO-Ph -> 2-EtO-pyrimidin-5-yl (dual CH->N; cLogP -1.21; TPSA +25.8 A^2)",
        "smiles": "CCOc1ncc(cn1)Cc2cc(ccc2Cl)[C@H]3[C@@H]([C@H]([C@@H]([C@H](O3)CO)O)O)O",
        "highlight_smarts": "CCOc1ncc(cn1)",
    },
    {
        "compound_id": "SGLT-OPT-6",
        "series": "Series_B_Selective_SGLT2",
        "parent_ccd": "7R3",
        "target_pdb": "7VSI",
        "target_chain": "A",
        "pocket_class": "SGLT2_Outward_Sel",
        "role": "InSilico_Sel_Oxetan3yloxy_Achiral",
        "edit_summary": "(3S)-THF -> achiral oxetan-3-yloxy on 7VSI (removes 6th stereocenter; cLogP 1.22)",
        "smiles": "O1CC(C1)Oc2ccc(cc2)Cc3cc(ccc3Cl)[C@H]4[C@@H]([C@H]([C@@H]([C@H](O4)CO)O)O)O",
        "highlight_smarts": "O1CC(C1)Oc2ccc(cc2)",
    },
]

# Five intact-stereochemistry steric rejection probes (all preserving 5 beta-D-C-glucoside chiral centers!)
REJ_PROBES = [
    {
        "compound_id": "SGLT-REJ-1",
        "series": "Rejection_8HG7_Dual",
        "parent_ccd": "LFL",
        "target_pdb": "8HG7",
        "target_chain": "A",
        "pocket_class": "SGLT2_Outward_Dual",
        "role": "Steric_Probe_Dual_DiTertButylAryl",
        "edit_summary": "Bulky 3,5-di-tert-butyl distal aryl ring (clashes Phe98/Phe453 outer gate)",
        "smiles": "CC(C)(C)c1cc(cc(c1)C(C)(C)C)Cc2cc(ccc2Cl)[C@H]3[C@@H]([C@H]([C@@H]([C@H](O3)SC)O)O)O",
        "highlight_smarts": "C(C)(C)C",
    },
    {
        "compound_id": "SGLT-REJ-2",
        "series": "Rejection_8HG7_Dual",
        "parent_ccd": "LFL",
        "target_pdb": "8HG7",
        "target_chain": "A",
        "pocket_class": "SGLT2_Outward_Dual",
        "role": "Steric_Probe_Dual_C6TertButylPhenylThio",
        "edit_summary": "Bulky C6 4-tBu-phenylthio replacing -SMe (clashes R1/R2 Val286/Ser460/Lys321)",
        "smiles": "CCOc1ccc(cc1)Cc2cc(ccc2Cl)[C@H]3[C@@H]([C@H]([C@@H]([C@H](O3)Sc4ccc(cc4)C(C)(C)C)O)O)O",
        "highlight_smarts": "Sc4ccc(cc4)C(C)(C)C",
    },
    {
        "compound_id": "SGLT-REJ-3",
        "series": "Rejection_8HEZ_Sel",
        "parent_ccd": "LE6",
        "target_pdb": "8HEZ",
        "target_chain": "A",
        "pocket_class": "SGLT2_Outward_Sel",
        "role": "Steric_Probe_Sel_26DiTertButylAryl",
        "edit_summary": "Bulky 2,6-di-tert-butyl distal aryl ring (clashes Val95/Leu283/Phe98)",
        "smiles": "CC(C)(C)c1cccc(c1Cc2cc(ccc2Cl)[C@H]3[C@@H]([C@H]([C@@H]([C@H](O3)CO)O)O)O)C(C)(C)C",
        "highlight_smarts": "C(C)(C)C",
    },
    {
        "compound_id": "SGLT-REJ-4",
        "series": "Rejection_8HEZ_Sel",
        "parent_ccd": "LE6",
        "target_pdb": "8HEZ",
        "target_chain": "A",
        "pocket_class": "SGLT2_Outward_Sel",
        "role": "Steric_Probe_Sel_TertButylBiphenyl",
        "edit_summary": "Bulky 4-(4-tert-butylphenyl) distal biphenyl extension (clashes R3 outer vestibule)",
        "smiles": "CC(C)(C)c1ccc(cc1)c2ccc(cc2)Cc3cc(ccc3Cl)[C@H]4[C@@H]([C@H]([C@@H]([C@H](O4)CO)O)O)O",
        "highlight_smarts": "c1ccc(cc1)c2ccc(cc2)",
    },
    {
        "compound_id": "SGLT-REJ-5",
        "series": "Rejection_8HEZ_Sel",
        "parent_ccd": "LE6",
        "target_pdb": "8HEZ",
        "target_chain": "A",
        "pocket_class": "SGLT2_Outward_Sel",
        "role": "Steric_Probe_Sel_CentralBiphenylClReplace",
        "edit_summary": "Bulky 4-tert-butylphenyl replacing central 4-Cl (clashes TM2/TM3 Phe98/Val157 wall)",
        "smiles": "CCOc1ccc(cc1)Cc2cc(ccc2c3ccc(cc3)C(C)(C)C)[C@H]4[C@@H]([C@H]([C@@H]([C@H](O4)CO)O)O)O",
        "highlight_smarts": "c3ccc(cc3)C(C)(C)C",
    },
]


def fetch_ccd_info(ccd_id: str) -> dict[str, Any]:
    jp = CCD_DIR / f"{ccd_id}_rest.json"
    cif_p = CCD_DIR / f"{ccd_id}.cif"
    if not jp.exists():
        r = SESSION.get(f"https://data.rcsb.org/rest/v1/core/chemcomp/{ccd_id}", timeout=30)
        r.raise_for_status()
        jp.write_text(r.text, encoding="utf-8")
    if not cif_p.exists():
        r2 = SESSION.get(f"https://files.rcsb.org/ligands/download/{ccd_id}.cif", timeout=30)
        r2.raise_for_status()
        cif_p.write_text(r2.text, encoding="utf-8")
    d = json.loads(jp.read_text(encoding="utf-8"))
    descs = d.get("pdbx_chem_comp_descriptor") or []
    smi = next((x["descriptor"] for x in descs if x.get("type") == "SMILES_CANONICAL" and "OpenEye" in str(x.get("program", ""))), "")
    if not smi:
        smi = (d.get("rcsb_chem_comp_descriptor") or {}).get("smilesstereo", "")
    return {
        "ccd_id": ccd_id,
        "name": (d.get("chem_comp") or {}).get("name", ""),
        "smiles": smi,
        "cif_path": cif_p,
    }


def get_cip_signature(mol: Chem.Mol) -> list[tuple[str, str]]:
    m = Chem.Mol(mol)
    rdCIPLabeler.AssignCIPLabels(m)
    return [(a.GetSymbol(), a.GetProp("_CIPCode")) for a in m.GetAtoms() if a.HasProp("_CIPCode")]


def verify_atom_mapped_cip_isomorphism(mol_ccd: Chem.Mol, mol_3d: Chem.Mol, allow_unresolved_tail: bool = False) -> tuple[bool, int, str]:
    """Verify exact canonical isomeric SMILES equality AND atom-mapped CIP identity
    (strictly stronger than comparing sorted CIP lists!). When allow_unresolved_tail=True
    for disordered solvent-exposed cryo-EM tails (e.g. 1YI 37/42 heavy atoms in 7WMV),
    verifies exact chiral subgraph isomorphism and atom-mapped CIP identity across every
    chiral center.
    """
    n_ccd = mol_ccd.GetNumAtoms()
    n_3d = mol_3d.GetNumAtoms()
    ma = Chem.Mol(mol_ccd)
    mb = Chem.Mol(mol_3d)
    rdCIPLabeler.AssignCIPLabels(ma)
    rdCIPLabeler.AssignCIPLabels(mb)

    if n_3d == n_ccd:
        smi_a = Chem.MolToSmiles(mol_ccd, isomericSmiles=True, canonical=True)
        smi_b = Chem.MolToSmiles(mol_3d, isomericSmiles=True, canonical=True)
        if smi_a != smi_b:
            return False, 0, f"{n_3d}/{n_ccd}_SMILES_MISMATCH"
        match = ma.GetSubstructMatch(mb, useChirality=True)
        if len(match) != n_3d:
            return False, 0, f"{n_3d}/{n_ccd}_SUBGRAPH_FAIL"
        n_chiral = 0
        for idx_3d, idx_ccd in enumerate(match):
            aa = ma.GetAtomWithIdx(idx_ccd)
            ab = mb.GetAtomWithIdx(idx_3d)
            if aa.HasProp("_CIPCode") or ab.HasProp("_CIPCode"):
                if aa.GetProp("_CIPCode") != ab.GetProp("_CIPCode"):
                    return False, 0, f"{n_3d}/{n_ccd}_CIP_MISMATCH"
                n_chiral += 1
        return True, n_chiral, f"{n_3d}/{n_ccd}_FULL_CANONICAL_ISO"

    if not allow_unresolved_tail or n_3d > n_ccd:
        return False, 0, f"{n_3d}/{n_ccd}_ATOM_COUNT_MISMATCH"

    match = ma.GetSubstructMatch(mb, useChirality=True)
    if len(match) != n_3d:
        return False, 0, f"{n_3d}/{n_ccd}_CHIRAL_SUBGRAPH_FAIL"
    n_chiral = 0
    for idx_3d, idx_ccd in enumerate(match):
        aa = ma.GetAtomWithIdx(idx_ccd)
        ab = mb.GetAtomWithIdx(idx_3d)
        if aa.HasProp("_CIPCode") or ab.HasProp("_CIPCode"):
            if aa.GetProp("_CIPCode") != ab.GetProp("_CIPCode"):
                return False, 0, f"{n_3d}/{n_ccd}_CIP_MISMATCH"
            n_chiral += 1
    expected_chiral = sum(1 for a in ma.GetAtoms() if a.HasProp("_CIPCode"))
    if n_chiral != expected_chiral:
        return False, 0, f"{n_3d}/{n_ccd}_CHIRAL_COUNT_{n_chiral}_VS_{expected_chiral}"
    return True, n_chiral, f"{n_3d}/{n_ccd}_SUBGRAPH_5OF5_CHIRAL_MATCH"


def build_3d_mol_from_cif_and_mmcif(ccd_id: str, pdb_id: str, chain_id: str) -> tuple[Chem.Mol, np.ndarray]:
    """Reconstruct exact 3D RDKit molecule from official CCD CIF bond graph +
    experimental cryo-EM 3D heavy-atom coordinates from mmCIF.
    """
    cif_txt = (CCD_DIR / f"{ccd_id}.cif").read_text(encoding="utf-8")
    lines = cif_txt.splitlines()

    def parse_loop(prefix: str) -> tuple[list[str], list[list[str]]]:
        cols: list[str] = []
        rows: list[list[str]] = []
        in_loop = False
        for ln in lines:
            s = ln.strip()
            if s == "loop_":
                in_loop = False
                cols = []
                continue
            if s.startswith(prefix):
                in_loop = True
                cols.append(s)
                continue
            if in_loop:
                if not s or s.startswith("#") or s.startswith("_") or s == "loop_":
                    if cols:
                        break
                else:
                    toks = []
                    cur = ""
                    in_q = None
                    for ch in s:
                        if in_q:
                            if ch == in_q:
                                in_q = None
                            else:
                                cur += ch
                        elif ch in ("'", '"') and not cur:
                            in_q = ch
                        elif ch.isspace():
                            if cur:
                                toks.append(cur)
                                cur = ""
                        else:
                            cur += ch
                    if cur:
                        toks.append(cur)
                    if len(toks) >= len(cols):
                        rows.append(toks[: len(cols)])
        return cols, rows

    acols, arows = parse_loop("_chem_comp_atom.")
    bcols, brows = parse_loop("_chem_comp_bond.")
    ia_id = acols.index("_chem_comp_atom.atom_id")
    ia_el = acols.index("_chem_comp_atom.type_symbol")
    ia_chg = acols.index("_chem_comp_atom.charge") if "_chem_comp_atom.charge" in acols else -1
    atoms_list = []
    for r in arows:
        el = r[ia_el].strip().upper()
        if el == "H":
            continue
        chg = int(float(r[ia_chg])) if (ia_chg >= 0 and r[ia_chg] not in ("?", ".")) else 0
        atoms_list.append((r[ia_id].strip(), el, chg))

    ib1 = bcols.index("_chem_comp_bond.atom_id_1")
    ib2 = bcols.index("_chem_comp_bond.atom_id_2")
    ibo = bcols.index("_chem_comp_bond.value_order")
    bonds_list = [(r[ib1].strip(), r[ib2].strip(), r[ibo].strip().upper()) for r in brows]

    parser = MMCIFParser(QUIET=True)
    st = parser.get_structure(pdb_id, str(PDB_DIR / f"{pdb_id}.cif"))
    lres = [r for r in st[0][chain_id] if r.id[0] != " " and r.resname.strip() == ccd_id][0]
    coord_map = {a.get_name().strip(): np.array(a.coord, dtype=np.float64) for a in lres if (a.element or "C").strip().upper() != "H"}

    rw = Chem.RWMol()
    name_to_idx: dict[str, int] = {}
    for aname, el, chg in atoms_list:
        if aname not in coord_map:
            continue
        el_cap = el[0] + el[1:].lower() if len(el) > 1 else el
        at = Chem.Atom(el_cap)
        at.SetFormalCharge(chg)
        at.SetProp("_AtomName", aname)
        name_to_idx[aname] = rw.AddAtom(at)

    bo_map = {"SING": Chem.BondType.SINGLE, "DOUB": Chem.BondType.DOUBLE, "TRIP": Chem.BondType.TRIPLE, "AROM": Chem.BondType.AROMATIC}
    for a1, a2, bo in bonds_list:
        if a1 in name_to_idx and a2 in name_to_idx:
            rw.AddBond(name_to_idx[a1], name_to_idx[a2], bo_map.get(bo, Chem.BondType.SINGLE))

    mol = rw.GetMol()
    conf = Chem.Conformer(mol.GetNumAtoms())
    xyz_arr = np.zeros((mol.GetNumAtoms(), 3), dtype=np.float64)
    for aname, idx in name_to_idx.items():
        x, y, z = coord_map[aname]
        conf.SetAtomPosition(idx, (float(x), float(y), float(z)))
        xyz_arr[idx] = [x, y, z]
    mol.AddConformer(conf, assignId=True)
    Chem.SanitizeMol(mol)
    Chem.AssignStereochemistryFrom3D(mol)
    return mol, xyz_arr


def run_stereochemical_rejection_unit_tests(ccd_smiles: dict[str, str]) -> None:
    """Verify full mirror-image enantiomer rejection AND single-epimer rejection
    (C1 alpha-anomer, C4 beta-D-galactoside epimer, and 7R3 (3R)-THF epimer), plus
    anomeric distinction between cryo-EM substrates A1EFW and KQC.
    """
    controls = [
        # Full mirror-image enantiomers (all 5-6 chiral centers inverted)
        ("LFL", "CCOc1ccc(cc1)Cc2cc(ccc2Cl)[C@@H]3[C@H]([C@@H]([C@H]([C@@H](O3)SC)O)O)O", "LFL_full_mirror_5centers"),
        ("LE6", "CCOc1ccc(cc1)Cc2cc(ccc2Cl)[C@@H]3[C@H]([C@@H]([C@H]([C@@H](O3)CO)O)O)O", "LE6_full_mirror_5centers"),
        ("7R3", "c1cc(ccc1Cc2cc(ccc2Cl)[C@@H]3[C@H]([C@@H]([C@H]([C@@H](O3)CO)O)O)O)O[C@@H]4CCOC4", "7R3_full_mirror_6centers"),
        # Single-epimer inversions (ONLY 1 of 5-6 chiral centers inverted!)
        ("LFL", "CCOc1ccc(cc1)Cc2cc(ccc2Cl)[C@@H]3[C@@H]([C@H]([C@@H]([C@H](O3)SC)O)O)O", "LFL_C1_alpha_anomer"),
        ("LFL", "CCOc1ccc(cc1)Cc2cc(ccc2Cl)[C@H]3[C@@H]([C@H]([C@H]([C@H](O3)SC)O)O)O", "LFL_C4_galactoside_epimer"),
        ("LE6", "CCOc1ccc(cc1)Cc2cc(ccc2Cl)[C@@H]3[C@@H]([C@H]([C@@H]([C@H](O3)CO)O)O)O", "LE6_C1_alpha_anomer"),
        ("LE6", "CCOc1ccc(cc1)Cc2cc(ccc2Cl)[C@H]3[C@@H]([C@H]([C@H]([C@H](O3)CO)O)O)O", "LE6_C4_galactoside_epimer"),
        ("7R3", "c1cc(ccc1Cc2cc(ccc2Cl)[C@H]3[C@@H]([C@H]([C@@H]([C@H](O3)CO)O)O)O)O[C@@H]4CCOC4", "7R3_distal_3R_THF_epimer"),
    ]
    for cid, wrong_smi, label in controls:
        m_ok = Chem.MolFromSmiles(ccd_smiles[cid])
        m_bad = Chem.MolFromSmiles(wrong_smi)
        assert m_bad is not None, f"Invalid control SMILES for {label}"
        assert Chem.MolToSmiles(m_bad, isomericSmiles=False) == Chem.MolToSmiles(m_ok, isomericSmiles=False), f"2D graph mismatch: {label}"
        ok_iso, _, _ = verify_atom_mapped_cip_isomorphism(m_ok, m_bad, allow_unresolved_tail=False)
        assert not ok_iso, f"Stereochemical negative control NOT rejected: {label}"

    # Verify cryo-EM substrates A1EFW (alpha) and KQC (beta) are true C1 anomers
    m_a1 = Chem.MolFromSmiles(ccd_smiles["A1EFW"])
    m_kq = Chem.MolFromSmiles(ccd_smiles["KQC"])
    assert Chem.MolToSmiles(m_a1, isomericSmiles=False) == Chem.MolToSmiles(m_kq, isomericSmiles=False)
    assert Chem.MolToSmiles(m_a1, isomericSmiles=True) != Chem.MolToSmiles(m_kq, isomericSmiles=True)
    print(f"[PASS] Rejected all {len(controls)} stereochemical negative controls (3 full mirrors + 5 single-center anomer/galactoside/THF epimers) + verified A1EFW/KQC anomer pair")


def load_sglt2_to_sglt1_map() -> dict[int, int]:
    s2 = "".join(l.strip() for l in (VAR_DIR / "uniprot_P31639.fasta").read_text().splitlines() if not l.startswith(">"))
    s1 = "".join(l.strip() for l in (VAR_DIR / "uniprot_P13866.fasta").read_text().splitlines() if not l.startswith(">"))
    aligner = Align.PairwiseAligner()
    aligner.mode = "global"
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score = -10.0
    aligner.extend_gap_score = -0.5
    aln = aligner.align(s2, s1)[0]
    mp: dict[int, int] = {}
    for (b2, e2), (b1, e1) in zip(aln.aligned[0], aln.aligned[1]):
        for i in range(e2 - b2):
            mp[b2 + i + 1] = b1 + i + 1
    return mp


def extract_receptor_heavy_atoms(pdb_id: str, chains: tuple[str, ...] = ("A", "B")) -> tuple[np.ndarray, list[str]]:
    parser = MMCIFParser(QUIET=True)
    st = parser.get_structure(pdb_id, str(PDB_DIR / f"{pdb_id}.cif"))
    coords, labels = [], []
    for ch in st[0]:
        if ch.id not in chains:
            continue
        for res in ch:
            if res.id[0] != " ":
                continue
            for a in res:
                if (a.element or "C").strip().upper() == "H":
                    continue
                coords.append(np.array(a.coord, dtype=np.float64))
                labels.append(f"{ch.id}:{res.resname.strip()}{res.id[1]}.{a.get_name()}")
    return np.array(coords, dtype=np.float64), labels


def align_receptor_onto_sglt2_ref(
    mov_pdb: str, mov_is_sglt1: bool, ref_pdb: str, s2_to_s1: dict[int, int]
) -> tuple[np.ndarray, list[str], float]:
    """Superpose mov_pdb Chain A onto ref_pdb (SGLT2) Chain A across BLOSUM62-aligned
    transmembrane core C-alpha atoms (SGLT2 residues 60..530), returning transformed
    heavy-atom coordinates, labels, and C-alpha RMSD.
    """
    parser = MMCIFParser(QUIET=True)
    st_ref = parser.get_structure(ref_pdb, str(PDB_DIR / f"{ref_pdb}.cif"))
    st_mov = parser.get_structure(mov_pdb, str(PDB_DIR / f"{mov_pdb}.cif"))

    ref_ca = {r.id[1]: r["CA"] for r in st_ref[0]["A"] if r.id[0] == " " and 60 <= r.id[1] <= 530 and "CA" in r}
    mov_ca = {r.id[1]: r["CA"] for r in st_mov[0]["A"] if r.id[0] == " " and "CA" in r}

    ref_atoms, mov_atoms = [], []
    for p2 in sorted(ref_ca):
        pm = s2_to_s1.get(p2) if mov_is_sglt1 else p2
        if pm is not None and pm in mov_ca:
            ref_atoms.append(ref_ca[p2])
            mov_atoms.append(mov_ca[pm])
    assert len(ref_atoms) >= 350, f"Too few aligned CAs ({len(ref_atoms)}) for {mov_pdb}->{ref_pdb}"

    sup = Superimposer()
    sup.set_atoms(ref_atoms, mov_atoms)
    rot, tran = sup.rotran

    coords, labels = [], []
    for ch in st_mov[0]:
        if ch.id not in ("A", "B"):
            continue
        for res in ch:
            if res.id[0] != " ":
                continue
            for a in res:
                if (a.element or "C").strip().upper() == "H":
                    continue
                coords.append(np.dot(np.array(a.coord, dtype=np.float64), rot) + tran)
                labels.append(f"{ch.id}:{res.resname.strip()}{res.id[1]}.{a.get_name()}")
    return np.array(coords, dtype=np.float64), labels, float(sup.rms)


def min_clearance(lig_xyz: np.ndarray, prot_xyz: np.ndarray, prot_labels: list[str]) -> tuple[float, str]:
    dmat = np.linalg.norm(prot_xyz[:, None, :] - lig_xyz[None, :, :], axis=2)
    flat_idx = int(np.argmin(dmat))
    p_idx = flat_idx // dmat.shape[1]
    return float(dmat.flat[flat_idx]), prot_labels[p_idx]


def compute_descriptors(smiles: str) -> dict[str, Any]:
    m = Chem.MolFromSmiles(smiles)
    assert m is not None, f"Invalid SMILES: {smiles}"
    mw = float(Descriptors.MolWt(m))
    clogp = float(Crippen.MolLogP(m))
    tpsa = float(rdMolDescriptors.CalcTPSA(m))
    hbd = int(rdMolDescriptors.CalcNumHBD(m))
    hba = int(rdMolDescriptors.CalcNumHBA(m))
    rot = int(rdMolDescriptors.CalcNumRotatableBonds(m))
    qed = float(QED.qed(m))
    fsp3 = float(rdMolDescriptors.CalcFractionCSP3(m))
    pains = len(PAINS_CAT.GetMatches(m))
    brenk = len(BRENK_CAT.GetMatches(m))
    ro5 = sum([mw > 500.0, clogp > 5.0, hbd > 5, hba > 10])
    canonical = Chem.MolToSmiles(m, isomericSmiles=True, canonical=True)
    cips = get_cip_signature(Chem.MolFromSmiles(canonical))
    return {
        "mw": round(mw, 2),
        "clogp": round(clogp, 2),
        "tpsa": round(tpsa, 2),
        "hbd": hbd,
        "hba": hba,
        "rot_bonds": rot,
        "fsp3": round(fsp3, 3),
        "qed": round(qed, 3),
        "pains_alerts": pains,
        "brenk_alerts": brenk,
        "ro5_violations": ro5,
        "n_chiral_centers": len(cips),
        "cip_signature": ",".join(f"{el}:{cfg}" for el, cfg in cips),
        "canonical_isomeric_smiles": canonical,
    }


def screen_analog_3d(
    smiles: str,
    parent_mol_3d: Chem.Mol,
    target_prot_xyz: np.ndarray,
    target_prot_labels: list[str],
    ctrl_receptors: dict[str, tuple[np.ndarray, list[str]]],
) -> dict[str, Any]:
    """Deterministic 5-seed ([42, 7, 13, 99, 2026]) core-constrained ETKDGv3 + tethered
    MMFF94 3D screening with strict post-minimization AssignStereochemistryFrom3D
    canonical isomeric SMILES verification on EVERY seed.
    """
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None
    expected_can_iso = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)

    # First find element-strict MCS (which preserves all 5 sugar chiral centers + central ring!)
    # so ConstrainedEmbed positions ALL chiral hydrogens properly via distance geometry!
    mcs_exact = rdFMCS.FindMCS(
        [parent_mol_3d, mol],
        atomCompare=rdFMCS.AtomCompare.CompareElements,
        bondCompare=rdFMCS.BondCompare.CompareOrderExact,
        ringMatchesRingOnly=True,
        completeRingsOnly=True,
        timeout=10,
    )
    q_exact = Chem.MolFromSmarts(mcs_exact.smartsString)
    mp_exact = parent_mol_3d.GetSubstructMatch(q_exact, useChirality=True)
    mc_exact = mol.GetSubstructMatch(q_exact, useChirality=True)
    if len(mp_exact) != len(mc_exact) or len(mc_exact) < 10:
        mp_exact = parent_mol_3d.GetSubstructMatch(q_exact)
        mc_exact = mol.GetSubstructMatch(q_exact)

    # Also find element-agnostic MCS for full scaffold RMSD & position tethering (e.g. CH->N pyridine)
    mcs = rdFMCS.FindMCS(
        [parent_mol_3d, mol],
        atomCompare=rdFMCS.AtomCompare.CompareAnyHeavyAtom,
        bondCompare=rdFMCS.BondCompare.CompareAny,
        ringMatchesRingOnly=True,
        completeRingsOnly=True,
        timeout=10,
    )
    q_mcs = Chem.MolFromSmarts(mcs.smartsString)
    m_parent = parent_mol_3d.GetSubstructMatch(q_mcs, useChirality=True)
    m_cand = mol.GetSubstructMatch(q_mcs, useChirality=True)
    if len(m_parent) != len(m_cand) or len(m_cand) < 12:
        m_parent = parent_mol_3d.GetSubstructMatch(q_mcs)
        m_cand = mol.GetSubstructMatch(q_mcs)
    assert len(m_parent) == len(m_cand) and len(m_cand) >= 12, f"Weak MCS ({len(m_cand)} atoms) for {smiles}"

    # Build element-strict 3D core molecule from parent_mol_3d for ConstrainedEmbed
    p_conf = parent_mol_3d.GetConformer()
    rw_core = Chem.RWMol()
    p_to_core: dict[int, int] = {}
    for p_idx in mp_exact:
        a = parent_mol_3d.GetAtomWithIdx(p_idx)
        na = Chem.Atom(a.GetAtomicNum())
        na.SetFormalCharge(a.GetFormalCharge())
        p_to_core[p_idx] = rw_core.AddAtom(na)
    mp_exact_set = set(mp_exact)
    for b in parent_mol_3d.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if u in mp_exact_set and v in mp_exact_set:
            rw_core.AddBond(p_to_core[u], p_to_core[v], b.GetBondType())
    core_3d = rw_core.GetMol()
    c_conf = Chem.Conformer(core_3d.GetNumAtoms())
    for p_idx, core_i in p_to_core.items():
        c_conf.SetAtomPosition(core_i, p_conf.GetAtomPosition(p_idx))
    core_3d.AddConformer(c_conf, assignId=True)
    Chem.SanitizeMol(core_3d, sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_KEKULIZE)
    Chem.AssignStereochemistryFrom3D(core_3d)

    atom_pairs = [(c_idx, p_idx) for p_idx, c_idx in zip(m_parent, m_cand)]
    best_rec: dict[str, Any] | None = None
    seeds_verified = 0

    for seed in SEEDS:
        mol_h = Chem.AddHs(mol)
        cid = -1
        try:
            m_sub = mol_h.GetSubstructMatch(core_3d, useChirality=True)
            if len(m_sub) == core_3d.GetNumAtoms():
                AllChem.ConstrainedEmbed(mol_h, core_3d, useTethers=True, randomseed=seed)
                cid = 0
        except Exception:
            cid = -1

        if cid < 0:
            params = AllChem.ETKDGv3()
            params.randomSeed = seed
            params.enforceChirality = True
            cid = AllChem.EmbedMolecule(mol_h, params)
            assert cid >= 0, f"ETKDGv3 failed for {smiles}, seed {seed}"
            AllChem.AlignMol(mol_h, parent_mol_3d, prbCid=cid, refCid=0, atomMap=atom_pairs)

        # Align rigid conformer onto full element-agnostic MCS before gentle tethered MMFF94 minimization
        AllChem.AlignMol(mol_h, parent_mol_3d, prbCid=cid, refCid=0, atomMap=atom_pairs)
        props = AllChem.MMFFGetMoleculeProperties(mol_h)
        if props is not None:
            ff = AllChem.MMFFGetMoleculeForceField(mol_h, props, confId=cid)
            if ff is not None:
                for c_idx in mc_exact:
                    ff.MMFFAddPositionConstraint(c_idx, 0.05, 250.0)
                ff.Minimize(maxIts=500)
        core_rmsd = float(AllChem.AlignMol(mol_h, parent_mol_3d, prbCid=cid, refCid=0, atomMap=atom_pairs))

        mol_noh = Chem.RemoveHs(mol_h)
        Chem.AssignStereochemistryFrom3D(mol_noh, confId=cid, replaceExistingTags=True)
        got_can_iso = Chem.MolToSmiles(mol_noh, isomericSmiles=True, canonical=True)
        assert got_can_iso == expected_can_iso, (
            f"3D stereochemistry inversion on seed {seed}!\n  expected={expected_can_iso}\n  got={got_can_iso}"
        )
        seeds_verified += 1

        conf = mol_noh.GetConformer(cid)
        xyz = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in range(mol_noh.GetNumAtoms())])
        clr_t, res_t = min_clearance(xyz, target_prot_xyz, target_prot_labels)

        if best_rec is None or (clr_t > best_rec["target_min_dist_A"] + 1e-4) or (abs(clr_t - best_rec["target_min_dist_A"]) <= 1e-4 and core_rmsd < best_rec["core_rmsd_A"]):
            ctrl_out = {}
            for cname, (cxyz, clbls) in ctrl_receptors.items():
                d_c, r_c = min_clearance(xyz, cxyz, clbls)
                ctrl_out[cname] = (round(d_c, 3), r_c)
            best_rec = {
                "best_seed": seed,
                "mcs_atoms": len(m_cand),
                "core_rmsd_A": round(core_rmsd, 3),
                "target_min_dist_A": round(clr_t, 3),
                "target_closest_atom": res_t,
                "ctrl_out": ctrl_out,
            }

    assert seeds_verified == len(SEEDS) and best_rec is not None
    best_rec["seeds_stereo_verified"] = seeds_verified
    return best_rec


def main() -> None:
    print("=== PILLAR 4: RCSB CCD 3D-STEREO VERIFICATION & DUAL-TRANSPORTER RDKIT 3D SCREENING ===")
    ccd_infos: dict[str, dict[str, Any]] = {}
    ccd_smiles: dict[str, str] = {}
    mols_3d: dict[str, Chem.Mol] = {}
    native_xyz: dict[str, np.ndarray] = {}

    ccd_verify_note: dict[str, str] = {}
    for ccd_id, label, pdb_id, ch_id, pclass, role in CCD_BENCHMARKS:
        info = fetch_ccd_info(ccd_id)
        ccd_infos[ccd_id] = info
        ccd_smiles[ccd_id] = info["smiles"]
        m_ccd = Chem.MolFromSmiles(info["smiles"])
        m_3d, xyz_3d = build_3d_mol_from_cif_and_mmcif(ccd_id, pdb_id, ch_id)
        ok_iso, n_chiral, vnote = verify_atom_mapped_cip_isomorphism(m_ccd, m_3d, allow_unresolved_tail=(ccd_id == "1YI"))
        assert ok_iso, f"3D cryo-EM vs CCD canonical isomeric mismatch for {ccd_id} in {pdb_id}: {vnote}"
        mols_3d[ccd_id] = m_3d
        native_xyz[ccd_id] = xyz_3d
        ccd_verify_note[ccd_id] = vnote
        print(f"  [PASS] {ccd_id:5s} ({pdb_id}): {vnote} ({n_chiral} chiral centers)")

    run_stereochemical_rejection_unit_tests(ccd_smiles)

    # Extract target rigid receptors (8HG7 & 8HEZ) + same-transporter & cross-transporter SGLT1 controls!
    s2_to_s1 = load_sglt2_to_sglt1_map()
    prot_8hg7, lbl_8hg7 = extract_receptor_heavy_atoms("8HG7")
    prot_8hez, lbl_8hez = extract_receptor_heavy_atoms("8HEZ")
    prot_7vsi, lbl_7vsi = extract_receptor_heavy_atoms("7VSI")

    # Align every peer/cross-transporter control onto each of the 3 target scaffolds (8HG7, 8HEZ, 7VSI)
    ctrl_maps: dict[str, dict[str, tuple[np.ndarray, list[str]]]] = {}
    for ref_pdb in ("8HG7", "8HEZ", "7VSI"):
        cmap: dict[str, tuple[np.ndarray, list[str]]] = {}
        for cpdb, is_s1, cname in [
            ("8HG7", False, "ctrl_8HG7_SGLT2"),
            ("8HEZ", False, "ctrl_8HEZ_SGLT2"),
            ("7VSI", False, "ctrl_7VSI_SGLT2"),
            ("8HDH", False, "ctrl_8HDH_SGLT2"),
            ("7WMV", True, "ctrl_7WMV_SGLT1"),
            ("7YNI", True, "ctrl_7YNI_SGLT1"),
        ]:
            if cpdb == ref_pdb:
                continue
            xyz_a, lbl_a, rms = align_receptor_onto_sglt2_ref(cpdb, is_s1, ref_pdb, s2_to_s1)
            cmap[cname] = (xyz_a, lbl_a)
            print(f"  Aligned {cpdb} -> {ref_pdb}: CA RMSD = {rms:.3f} A")
        ctrl_maps[ref_pdb] = cmap

    rows = []

    # 1. Cryo-EM CCD reference rows (passed_3d_screen = NaN because unscreened references!)
    for ccd_id, label, pdb_id, ch_id, pclass, role in CCD_BENCHMARKS:
        desc = compute_descriptors(ccd_smiles[ccd_id])
        pxyz, plbl = extract_receptor_heavy_atoms(pdb_id)
        d_nat, r_nat = min_clearance(native_xyz[ccd_id], pxyz, plbl)
        # Also evaluate native LFL and LE6 in cross-transporter/peer controls for baseline!
        c_dict = {}
        if pdb_id in ctrl_maps:
            for k, (cx, cl) in ctrl_maps[pdb_id].items():
                dc, rc = min_clearance(native_xyz[ccd_id], cx, cl)
                c_dict[k] = (round(dc, 3), rc)

        rows.append({
            "compound_id": ccd_id,
            "compound_name": label,
            "record_class": "CCD_Reference",
            "series": pclass,
            "parent_ccd": ccd_id,
            "target_pdb": pdb_id,
            "role": role,
            "edit_summary": ccd_infos[ccd_id]["name"][:90],
            "smiles": desc["canonical_isomeric_smiles"],
            "highlight_smarts": "",
            "mw": desc["mw"], "clogp": desc["clogp"], "tpsa": desc["tpsa"],
            "hbd": desc["hbd"], "hba": desc["hba"], "rot_bonds": desc["rot_bonds"],
            "fsp3": desc["fsp3"], "qed": desc["qed"],
            "pains_alerts": desc["pains_alerts"], "brenk_alerts": desc["brenk_alerts"], "ro5_violations": desc["ro5_violations"],
            "n_chiral_centers": desc["n_chiral_centers"], "cip_signature": desc["cip_signature"],
            "ccd_3d_stereo_verified": True, "ccd_3d_verify_note": ccd_verify_note[ccd_id], "seeds_stereo_verified": np.nan,
            "best_seed": np.nan, "mcs_atoms": np.nan, "core_rmsd_A": 0.0,
            "target_min_dist_A": round(d_nat, 3), "target_closest_atom": r_nat,
            "ctrl_8HG7_SGLT2_A": c_dict.get("ctrl_8HG7_SGLT2", (np.nan, ""))[0],
            "ctrl_8HEZ_SGLT2_A": c_dict.get("ctrl_8HEZ_SGLT2", (np.nan, ""))[0],
            "ctrl_7VSI_SGLT2_A": c_dict.get("ctrl_7VSI_SGLT2", (np.nan, ""))[0],
            "ctrl_8HDH_SGLT2_A": c_dict.get("ctrl_8HDH_SGLT2", (np.nan, ""))[0],
            "ctrl_7WMV_SGLT1_A": c_dict.get("ctrl_7WMV_SGLT1", (np.nan, ""))[0],
            "ctrl_7WMV_SGLT1_atom": c_dict.get("ctrl_7WMV_SGLT1", (np.nan, ""))[1],
            "ctrl_7YNI_SGLT1_A": c_dict.get("ctrl_7YNI_SGLT1", (np.nan, ""))[0],
            "passed_3d_screen": np.nan,  # Explicitly NaN for unscreened reference rows
        })

    # 2. Screen all 6 OPT designs + 5 steric rejection probes
    target_receptors = {
        "8HG7": (prot_8hg7, lbl_8hg7),
        "8HEZ": (prot_8hez, lbl_8hez),
        "7VSI": (prot_7vsi, lbl_7vsi),
    }
    for rec_cls, group in [("InSilico_Analog", OPT_CANDIDATES), ("Steric_Rejection_Probe", REJ_PROBES)]:
        for cand in group:
            desc = compute_descriptors(cand["smiles"])
            p_mol = mols_3d[cand["parent_ccd"]]
            t_xyz, t_lbl = target_receptors[cand["target_pdb"]]
            ctrls = ctrl_maps[cand["target_pdb"]]
            sc = screen_analog_3d(cand["smiles"], p_mol, t_xyz, t_lbl, ctrls)

            passed = (
                sc["target_min_dist_A"] >= CLASH_CUTOFF_A
                and desc["pains_alerts"] == 0
                and desc["brenk_alerts"] == 0
                and desc["ro5_violations"] == 0
            )
            if rec_cls == "InSilico_Analog":
                assert desc["pains_alerts"] == 0 and desc["brenk_alerts"] == 0 and desc["ro5_violations"] == 0, f"Alert/Ro5 fail on {cand['compound_id']}: {desc}"
                assert passed, f"OPT candidate {cand['compound_id']} clashed ({sc['target_min_dist_A']} A at {sc['target_closest_atom']})"
            else:
                assert sc["target_min_dist_A"] < CLASH_CUTOFF_A, f"REJ probe {cand['compound_id']} failed to clash ({sc['target_min_dist_A']} A)!"

            rows.append({
                "compound_id": cand["compound_id"],
                "compound_name": cand["compound_id"],
                "record_class": rec_cls,
                "series": cand["series"],
                "parent_ccd": cand["parent_ccd"],
                "target_pdb": cand["target_pdb"],
                "role": cand["role"],
                "edit_summary": cand["edit_summary"],
                "smiles": desc["canonical_isomeric_smiles"],
                "highlight_smarts": cand["highlight_smarts"],
                "mw": desc["mw"], "clogp": desc["clogp"], "tpsa": desc["tpsa"],
                "hbd": desc["hbd"], "hba": desc["hba"], "rot_bonds": desc["rot_bonds"],
                "fsp3": desc["fsp3"], "qed": desc["qed"],
                "pains_alerts": desc["pains_alerts"], "brenk_alerts": desc["brenk_alerts"], "ro5_violations": desc["ro5_violations"],
                "n_chiral_centers": desc["n_chiral_centers"], "cip_signature": desc["cip_signature"],
                "ccd_3d_stereo_verified": True, "ccd_3d_verify_note": "5OF5_SEEDS_3D_STEREO_VERIFIED", "seeds_stereo_verified": sc["seeds_stereo_verified"],
                "best_seed": sc["best_seed"], "mcs_atoms": sc["mcs_atoms"], "core_rmsd_A": sc["core_rmsd_A"],
                "target_min_dist_A": sc["target_min_dist_A"], "target_closest_atom": sc["target_closest_atom"],
                "ctrl_8HG7_SGLT2_A": sc["ctrl_out"].get("ctrl_8HG7_SGLT2", (np.nan, ""))[0],
                "ctrl_8HEZ_SGLT2_A": sc["ctrl_out"].get("ctrl_8HEZ_SGLT2", (np.nan, ""))[0],
                "ctrl_7VSI_SGLT2_A": sc["ctrl_out"].get("ctrl_7VSI_SGLT2", (np.nan, ""))[0],
                "ctrl_8HDH_SGLT2_A": sc["ctrl_out"].get("ctrl_8HDH_SGLT2", (np.nan, ""))[0],
                "ctrl_7WMV_SGLT1_A": sc["ctrl_out"].get("ctrl_7WMV_SGLT1", (np.nan, ""))[0],
                "ctrl_7WMV_SGLT1_atom": sc["ctrl_out"].get("ctrl_7WMV_SGLT1", (np.nan, ""))[1],
                "ctrl_7YNI_SGLT1_A": sc["ctrl_out"].get("ctrl_7YNI_SGLT1", (np.nan, ""))[0],
                "passed_3d_screen": passed,
            })

    df = pd.DataFrame(rows)
    df.to_csv(BASE_DIR / "sglt_analog_candidates.csv", index=False)
    print(f"\n[PASS] Screened all 6 zero-alert OPT analogs (6/6 passed >= {CLASH_CUTOFF_A} A) & 5 steric probes (5/5 rejected < {CLASH_CUTOFF_A} A) with 55/55 seed 3D-chirality checks verified!")
    print(df[["compound_id", "record_class", "target_pdb", "mw", "clogp", "tpsa", "qed", "pains_alerts", "brenk_alerts", "ro5_violations", "target_min_dist_A", "ctrl_8HG7_SGLT2_A", "ctrl_8HEZ_SGLT2_A", "ctrl_7VSI_SGLT2_A", "ctrl_7WMV_SGLT1_A", "passed_3d_screen"]].to_string(index=False))


if __name__ == "__main__":
    main()
