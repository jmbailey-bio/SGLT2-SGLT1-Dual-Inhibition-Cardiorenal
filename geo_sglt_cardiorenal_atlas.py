#!/usr/bin/env python3
"""Pillar 1: SGLT2/SGLT1 Cardiorenal Target Genetics, Pivotal Clinical Trials,
Mendelian FRG/GGM Variants, and Zero-Overlap Three-Organ Human Transcriptomics
(Kidney vs. Left-Ventricle Myocardium vs. Small Intestine/Ileum).

Primary-source registry, variant, and expression analyses:
1. Open Targets Platform v4 GraphQL (exhaustively paginated with non-tautological
   assertion `len(fetched_ids) == associatedDiseases.count`) across 12 cardiorenal
   and glucose-transport targets and 7 live-verified ontologies (retaining overall
   and genetic_association datatype scores separately; absent associations as NaN),
   plus gnomAD pLI and LOEUF.
2. ClinicalTrials.gov v2 API live audit of 20 pivotal gliflozin trials spanning
   sotagliflozin, empagliflozin, dapagliflozin, canagliflozin, and ertugliflozin,
   with programmatic ACTUAL vs. ESTIMATED enrollment totals and explicit disclosure
   of the integrated CANVAS Program and early-terminated sotagliflozin studies.
3. Twenty UniProt-verified Mendelian coding variants (10 SLC5A2 P31639 FRG +
   10 SLC5A1 P13866 GGM) matched to hg38 MyVariant.info and current aggregate
   ClinVar germline classifications via NCBI E-utilities esummary, with embedded
   same-base (SLC5A1 R499H/R499P) and adjacent-base (SLC5A2 R132C/R132H) allele-
   disambiguation unit tests.
4. Zero-overlap multi-organ independent-donor human transcriptomics (N = 839
   distinct GSMs across 7 institutional series; zero technical reference RNA):
   - 4 independent-donor CKD/DKD kidney cohorts (N = 202): GSE175759 (RNA-seq TPM),
     GSE142025 (RNA-seq TPM), GSE104954_GPL22945 (microarray), GSE30529 (tubules).
   - 2 independent-donor LV myocardium HF cohorts (N = 377, never pooled into kidney):
     GSE116250 (RNA-seq TPM) and GSE57338 (microarray).
   - 1 independent-donor small-intestine/ileum cohort (N = 260, never pooled into
     kidney or heart): GSE57945 (RNA-seq TPM; 218 treatment-naive ileal CD vs. 42
     Non-IBD normal ileal controls; 62 ileal UC biopsies excluded).
   - Identical NCBI GRCh38.p13 TPM control-tissue baseline comparison across normal
     kidney (N = 31), non-failing LV myocardium (N = 14), and Non-IBD ileum (N = 42).
   - Full 18-gene panel with DL + modified HKSJ random-effects synthesis, full
     18-gene leave-one-cohort-out (LOCO) sensitivity, and RNA-seq sensitivity.

Tracked CSV outputs:
- sglt_genetics_trials_summary.csv
- sglt_human_variants.csv
- geo_sglt_cohort_audit.csv
- geo_sglt_expression_results.csv
"""

from __future__ import annotations

import gzip
import io
import json
import math
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from scipy import stats
from statsmodels.stats.multitest import multipletests

BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / ".cache"
GEO_DIR = CACHE_DIR / "geo"
VAR_DIR = CACHE_DIR / "variants"
for d in (CACHE_DIR, GEO_DIR, VAR_DIR):
    d.mkdir(parents=True, exist_ok=True)

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "SGLT2-SGLT1-Cardiorenal-Atlas/1.0 (academic reproducibility)"})

# ---------------------------------------------------------------------------
# 1. Open Targets Platform v4 (12 targets x 7 live-verified ontologies)
# ---------------------------------------------------------------------------
OT_TARGETS = [
    ("SLC5A2", "ENSG00000140675", "Sodium/glucose cotransporter 2 (SGLT2; renal proximal tubule)"),
    ("SLC5A1", "ENSG00000100170", "Sodium/glucose cotransporter 1 (SGLT1; intestine, heart, late PT)"),
    ("PDZK1IP1", "ENSG00000162366", "MAP17 obligate SGLT2/SGLT1 auxiliary subunit"),
    ("SLC2A2", "ENSG00000163581", "Basolateral facilitated glucose transporter GLUT2"),
    ("SLC2A1", "ENSG00000117394", "Ubiquitous/cardiac glucose transporter GLUT1"),
    ("SLC9A3", "ENSG00000066230", "Renal proximal tubular Na+/H+ exchanger NHE3"),
    ("SLC9A1", "ENSG00000090020", "Cardiac/ubiquitous Na+/H+ exchanger NHE1"),
    ("GCG", "ENSG00000115263", "Proglucagon / intestinal L-cell GLP-1 precursor"),
    ("GIPR", "ENSG00000010310", "Glucose-dependent insulinotropic polypeptide receptor"),
    ("PPARA", "ENSG00000186951", "Peroxisome proliferator-activated receptor alpha"),
    ("NR3C2", "ENSG00000151623", "Mineralocorticoid receptor (cardiorenal fibrosis axis)"),
    ("KCNH2", "ENSG00000055118", "hERG cardiac potassium channel (QT safety comparator)"),
]

OT_DISEASES = [
    ("MONDO_0005148", "T2DM", "type 2 diabetes mellitus"),
    ("MONDO_0005252", "HF", "heart failure"),
    ("MONDO_0005300", "CKD", "chronic kidney disease"),
    ("EFO_1001151", "FRG", "renal glycosuria"),
    ("MONDO_0011731", "GGM", "glucose-galactose malabsorption"),
    ("MONDO_0012819", "DKA", "diabetic ketoacidosis"),
    ("MONDO_1060198", "IschemicStroke", "ischemic stroke"),
]

OT_QUERY = """
query TargetAssoc($id: String!, $idx: Int!, $size: Int!) {
  target(ensemblId: $id) {
    id
    approvedSymbol
    geneticConstraint {
      constraintType
      exp
      obs
      oe
      oeLower
      oeUpper
      score
    }
    associatedDiseases(page: {index: $idx, size: $size}) {
      count
      rows {
        score
        disease { id name }
        datatypeScores { id score }
      }
    }
  }
}
"""


def fetch_open_targets_exhaustive(symbol: str, ensembl_id: str) -> dict[str, Any]:
    cache_p = CACHE_DIR / f"ot_{symbol}_{ensembl_id}.json"
    if cache_p.exists():
        data = json.loads(cache_p.read_text(encoding="utf-8"))
        if len(data["rows"]) == data["expected_count"]:
            return data

    rows_by_id: dict[str, dict[str, Any]] = {}
    expected_count: int | None = None
    constraint: list[dict[str, Any]] = []
    idx = 0
    page_size = 3000
    while True:
        r = SESSION.post(
            "https://api.platform.opentargets.org/api/v4/graphql",
            json={"query": OT_QUERY, "variables": {"id": ensembl_id, "idx": idx, "size": page_size}},
            timeout=60,
        )
        r.raise_for_status()
        payload = r.json()
        if payload.get("errors"):
            raise RuntimeError(f"Open Targets GraphQL error for {symbol}: {payload['errors']}")
        tgt = payload["data"]["target"]
        if tgt is None:
            raise RuntimeError(f"Open Targets returned null target for {symbol} ({ensembl_id})")
        approved = tgt["approvedSymbol"]
        assert approved == symbol, f"Symbol mismatch: expected {symbol}, got {approved}"
        if idx == 0:
            expected_count = int(tgt["associatedDiseases"]["count"])
            constraint = tgt.get("geneticConstraint") or []
        batch = tgt["associatedDiseases"]["rows"]
        for row in batch:
            rows_by_id[row["disease"]["id"]] = row
        if len(batch) < page_size or (idx + 1) * page_size >= (expected_count or 0):
            break
        idx += 1
        time.sleep(0.15)

    assert expected_count is not None
    if len(rows_by_id) != expected_count and expected_count > 3000:
        for alt_size in (2500, 1800, 1200):
            alt_rows: dict[str, dict[str, Any]] = {}
            a_idx = 0
            while True:
                r = SESSION.post(
                    "https://api.platform.opentargets.org/api/v4/graphql",
                    json={"query": OT_QUERY, "variables": {"id": ensembl_id, "idx": a_idx, "size": alt_size}},
                    timeout=60,
                )
                r.raise_for_status()
                batch = r.json()["data"]["target"]["associatedDiseases"]["rows"]
                for row in batch:
                    alt_rows[row["disease"]["id"]] = row
                if len(batch) < alt_size or (a_idx + 1) * alt_size >= expected_count:
                    break
                a_idx += 1
                time.sleep(0.15)
            rows_by_id.update(alt_rows)
            if len(rows_by_id) == expected_count:
                break
    assert len(rows_by_id) == expected_count, (
        f"Incomplete pagination for {symbol}: fetched {len(rows_by_id)} != count {expected_count}"
    )
    out = {
        "symbol": symbol,
        "ensembl_id": ensembl_id,
        "expected_count": expected_count,
        "geneticConstraint": constraint,
        "rows": rows_by_id,
    }
    cache_p.write_text(json.dumps(out), encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# 2. ClinicalTrials.gov v2 API (20 pivotal gliflozin outcome trials)
# ---------------------------------------------------------------------------
PIVOTAL_TRIALS = [
    ("NCT03315143", "Sotagliflozin", "SCORED", "Dual SGLT1/SGLT2", "T2DM + CKD CV/HF outcomes (terminated early)"),
    ("NCT03521934", "Sotagliflozin", "SOLOIST-WHF", "Dual SGLT1/SGLT2", "T2DM + worsening HF outcomes (terminated early)"),
    ("NCT05562063", "Sotagliflozin", "SOTA-P-CARDIA", "Dual SGLT1/SGLT2", "Non-diabetic HFpEF cardiac remodeling Phase 4"),
    ("NCT02384941", "Sotagliflozin", "inTandem1", "Dual SGLT1/SGLT2", "T1DM adjunct insulin Phase 3 (North America)"),
    ("NCT02531035", "Sotagliflozin", "inTandem3", "Dual SGLT1/SGLT2", "T1DM global Phase 3 (DKA benchmark)"),
    ("NCT01131676", "Empagliflozin", "EMPA-REG OUTCOME", "Selective SGLT2", "T2DM + established ASCVD CV outcomes"),
    ("NCT03057977", "Empagliflozin", "EMPEROR-Reduced", "Selective SGLT2", "HFrEF CV death or HF hospitalization"),
    ("NCT03057951", "Empagliflozin", "EMPEROR-Preserved", "Selective SGLT2", "HFpEF CV death or HF hospitalization"),
    ("NCT03594110", "Empagliflozin", "EMPA-KIDNEY", "Selective SGLT2", "Broad CKD progression or CV death"),
    ("NCT04509674", "Empagliflozin", "EMPACT-MI", "Selective SGLT2", "Post-acute MI HF or mortality outcomes"),
    ("NCT04157751", "Empagliflozin", "EMPULSE", "Selective SGLT2", "Acute hospitalized HF win-ratio outcomes"),
    ("NCT03036124", "Dapagliflozin", "DAPA-HF", "Selective SGLT2", "HFrEF CV death or worsening HF"),
    ("NCT03619213", "Dapagliflozin", "DELIVER", "Selective SGLT2", "HFmrEF/HFpEF CV death or worsening HF"),
    ("NCT03036150", "Dapagliflozin", "DAPA-CKD", "Selective SGLT2", "CKD with or without T2DM renal/CV outcomes"),
    ("NCT01730534", "Dapagliflozin", "DECLARE-TIMI 58", "Selective SGLT2", "T2DM MACE and CV death/HF hospitalization"),
    ("NCT04564742", "Dapagliflozin", "DAPA-MI", "Selective SGLT2", "Post-acute MI cardiometabolic outcomes"),
    ("NCT01032629", "Canagliflozin", "CANVAS", "Mod-Sel SGLT2", "T2DM CV safety (CANVAS Program part 1; amputation signal)"),
    ("NCT01989754", "Canagliflozin", "CANVAS-R", "Mod-Sel SGLT2", "T2DM renal/CV safety (CANVAS Program part 2)"),
    ("NCT02065791", "Canagliflozin", "CREDENCE", "Mod-Sel SGLT2", "T2DM + albuminuric CKD primary renal outcomes"),
    ("NCT01986881", "Ertugliflozin", "VERTIS CV", "Selective SGLT2", "T2DM + ASCVD CV outcomes"),
]


def fetch_ctgov_trial(nct_id: str) -> dict[str, Any]:
    cp = CACHE_DIR / f"ct_{nct_id}.json"
    if cp.exists():
        return json.loads(cp.read_text(encoding="utf-8"))
    r = SESSION.get(f"https://clinicaltrials.gov/api/v2/studies/{nct_id}", timeout=30)
    r.raise_for_status()
    data = r.json()
    cp.write_text(json.dumps(data), encoding="utf-8")
    time.sleep(0.12)
    return data


# ---------------------------------------------------------------------------
# 3. UniProt P31639 (SLC5A2) & P13866 (SLC5A1) + MyVariant hg38 + ClinVar
# ---------------------------------------------------------------------------
CURATED_VARIANTS = [
    # 10 SLC5A2 (P31639, 672 aa) Familial Renal Glucosuria (FRG) variants
    ("SLC5A2", "P31639", "A89T", "FRG_LoF", "TM2_Core"),
    ("SLC5A2", "P31639", "F98L", "FRG_LoF", "TM2_AglyconeGate_R3"),
    ("SLC5A2", "P31639", "E99K", "FRG_Pocket_VUS", "TM2_SugarCage_R1"),
    ("SLC5A2", "P31639", "A102V", "FRG_Pocket_VUS", "TM2_ConservedPocket_R3"),
    ("SLC5A2", "P31639", "R132C", "FRG_LoF", "TM3_Core"),
    ("SLC5A2", "P31639", "L145R", "FRG_LoF", "TM3_Core"),
    ("SLC5A2", "P31639", "H268Y", "FRG_Loop_VUS", "EL3_ExtracellularLoop_R4"),
    ("SLC5A2", "P31639", "K321R", "FRG_LoF", "TM7_SugarCage_R1"),
    ("SLC5A2", "P31639", "R368W", "FRG_LoF", "TM8_Core"),
    ("SLC5A2", "P31639", "R479G", "FRG_LoF", "TM11_Core"),
    # 10 SLC5A1 (P13866, 664 aa) Congenital Glucose-Galactose Malabsorption (GGM) variants
    ("SLC5A1", "P13866", "D28N", "GGM_LoF", "TM0_Nterm"),
    ("SLC5A1", "P13866", "I98T", "GGM_SelectivityShell_VUS", "TM2_DivergentShell_R2"),
    ("SLC5A1", "P13866", "S159P", "GGM_LoF", "TM4_Core"),
    ("SLC5A1", "P13866", "C255W", "GGM_LoF", "EL3_Disulfide"),
    ("SLC5A1", "P13866", "C292Y", "GGM_LoF", "TM7_PocketWall"),
    ("SLC5A1", "P13866", "R300H", "GGM_LoF", "TM7_InnerGate"),
    ("SLC5A1", "P13866", "C355S", "GGM_LoF", "EL4_Disulfide"),
    ("SLC5A1", "P13866", "Q457R", "GGM_LoF", "TM10_SugarCage_R1"),
    ("SLC5A1", "P13866", "R499H", "GGM_LoF", "TM11_Multiallelic"),
    ("SLC5A1", "P13866", "R499P", "GGM_LoF", "TM11_Multiallelic"),
]


def _pick_first_float(val: Any) -> float:
    if val is None:
        return float("nan")
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, list):
        nums = [float(x) for x in val if isinstance(x, (int, float))]
        return float(max(nums)) if nums else float("nan")
    return float("nan")


def select_canonical_variant_hit(
    hits: list[dict[str, Any]], ref_aa: str, pos: int, alt_aa: str
) -> dict[str, Any] | None:
    """Disambiguate multiallelic / same-base / adjacent-base MyVariant hits strictly
    by matching (ref_aa, pos, alt_aa) on canonical transporter isoform.
    """
    matched = []
    for h in hits:
        aa = (h.get("dbnsfp") or {}).get("aa") or {}
        h_ref = str(aa.get("ref") or "").upper()
        h_alt = str(aa.get("alt") or "").upper()
        h_pos = aa.get("pos")
        poss = h_pos if isinstance(h_pos, list) else [h_pos]
        if h_ref == ref_aa and h_alt == alt_aa and pos in poss:
            has_cv = 1 if h.get("clinvar") else 0
            cadd = _pick_first_float(((h.get("dbnsfp") or {}).get("cadd") or {}).get("phred"))
            matched.append((has_cv, 0.0 if math.isnan(cadd) else cadd, str(h.get("_id", "")), h))
    if not matched:
        return None
    matched.sort(key=lambda x: (-x[0], -x[1], x[2]))
    return matched[0][3]


def _test_multiallelic_disambiguation() -> None:
    """Unit tests distinguishing same-base (SLC5A1 R499H vs R499P) and adjacent-base
    (SLC5A2 R132C vs R132H vs R132S) substitutions at identical protein residues.
    """
    fake_sglt1 = [
        {"_id": "chr22:g.32102068G>A", "dbnsfp": {"aa": {"ref": "R", "pos": [499], "alt": "H"}, "cadd": {"phred": 28.0}}, "clinvar": {"variant_id": 2138439}},
        {"_id": "chr22:g.32102068G>C", "dbnsfp": {"aa": {"ref": "R", "pos": [499], "alt": "P"}, "cadd": {"phred": 31.0}}, "clinvar": {"variant_id": 1686213}},
        {"_id": "chr22:g.32102068G>T", "dbnsfp": {"aa": {"ref": "R", "pos": [499], "alt": "L"}, "cadd": {"phred": 27.0}}},
    ]
    h_h = select_canonical_variant_hit(fake_sglt1, "R", 499, "H")
    h_p = select_canonical_variant_hit(fake_sglt1, "R", 499, "P")
    h_w = select_canonical_variant_hit(fake_sglt1, "R", 499, "W")
    assert h_h is not None and h_h["clinvar"]["variant_id"] == 2138439
    assert h_p is not None and h_p["clinvar"]["variant_id"] == 1686213
    assert h_w is None

    fake_sglt2 = [
        {"_id": "chr16:g.31485819C>T", "dbnsfp": {"aa": {"ref": "R", "pos": [132], "alt": "C"}, "cadd": {"phred": 29.0}}, "clinvar": {"variant_id": 3580288}},
        {"_id": "chr16:g.31485820G>A", "dbnsfp": {"aa": {"ref": "R", "pos": [132], "alt": "H"}, "cadd": {"phred": 26.0}}, "clinvar": {"variant_id": 161605}},
        {"_id": "chr16:g.31485819C>A", "dbnsfp": {"aa": {"ref": "R", "pos": [132], "alt": "S"}, "cadd": {"phred": 25.0}}, "clinvar": {"variant_id": 2514529}},
    ]
    h_c = select_canonical_variant_hit(fake_sglt2, "R", 132, "C")
    h_r132h = select_canonical_variant_hit(fake_sglt2, "R", 132, "H")
    assert h_c is not None and h_c["clinvar"]["variant_id"] == 3580288
    assert h_r132h is not None and h_r132h["clinvar"]["variant_id"] == 161605
    print("[PASS] Allele-disambiguation unit tests passed (same-base R499H/R499P + adjacent-base R132C/R132H)")


def fetch_uniprot_seq_and_vars(up_id: str, expected_len: int) -> tuple[str, dict[str, dict[str, Any]]]:
    fasta_p = VAR_DIR / f"uniprot_{up_id}.fasta"
    if not fasta_p.exists():
        r = SESSION.get(f"https://rest.uniprot.org/uniprotkb/{up_id}.fasta", timeout=30)
        r.raise_for_status()
        fasta_p.write_text(r.text, encoding="utf-8")
    seq = "".join(ln.strip() for ln in fasta_p.read_text(encoding="utf-8").splitlines() if not ln.startswith(">"))
    assert len(seq) == expected_len, f"Expected UniProt {up_id} length {expected_len}, got {len(seq)}"

    json_p = VAR_DIR / f"uniprot_{up_id}.json"
    if not json_p.exists():
        r = SESSION.get(f"https://rest.uniprot.org/uniprotkb/{up_id}.json", timeout=30)
        r.raise_for_status()
        json_p.write_bytes(r.content)
    ann = json.loads(json_p.read_text(encoding="utf-8"))
    nvars: dict[str, dict[str, Any]] = {}
    for feat in ann.get("features", []):
        if feat.get("type") == "Natural variant" and "alternativeSequence" in feat:
            chg = feat["alternativeSequence"]
            for alt in chg.get("alternativeSequences", []):
                nm = f"{chg.get('originalSequence', '')}{feat['location']['start']['value']}{alt}"
                nvars[nm] = feat
    return seq, nvars


def build_variant_table() -> pd.DataFrame:
    _test_multiallelic_disambiguation()
    seqs: dict[str, str] = {}
    nvars_by_gene: dict[str, dict[str, dict[str, Any]]] = {}
    seqs["SLC5A2"], nvars_by_gene["SLC5A2"] = fetch_uniprot_seq_and_vars("P31639", 672)
    seqs["SLC5A1"], nvars_by_gene["SLC5A1"] = fetch_uniprot_seq_and_vars("P13866", 664)

    selected: dict[tuple[str, str], dict[str, Any]] = {}
    for gene in ("SLC5A2", "SLC5A1"):
        g_vars = [v for v in CURATED_VARIANTS if v[0] == gene]
        pos_list = sorted({int(v[2][1:-1]) for v in g_vars})
        mv_cache = VAR_DIR / f"myvariant_{gene.lower()}_hg38.json"
        if mv_cache.exists():
            mv_data = json.loads(mv_cache.read_text(encoding="utf-8"))
        else:
            q = f"dbnsfp.genename:{gene} AND dbnsfp.aa.pos:({' OR '.join(str(p) for p in pos_list)})"
            r = SESSION.get(
                "https://myvariant.info/v1/query",
                params={
                    "q": q,
                    "assembly": "hg38",
                    "size": 500,
                    "fields": (
                        "dbnsfp.aa,dbnsfp.revel.score,dbnsfp.cadd.phred,"
                        "clinvar.variant_id,clinvar.rcv.clinical_significance,"
                        "clinvar.rcv.conditions.name,gnomad_exome.af.af,gnomad_genome.af.af"
                    ),
                },
                timeout=40,
            )
            r.raise_for_status()
            mv_data = r.json()
            assert int(mv_data.get("total", 0)) == len(mv_data.get("hits", [])), f"MyVariant query truncated for {gene}!"
            mv_cache.write_text(json.dumps(mv_data), encoding="utf-8")

        hits = mv_data.get("hits", [])
        for _, _, var_id, _, _ in g_vars:
            wt_aa, pos, mut_aa = var_id[0], int(var_id[1:-1]), var_id[-1]
            assert seqs[gene][pos - 1] == wt_aa, f"UniProt mismatch for {gene} {var_id}"
            hit = select_canonical_variant_hit(hits, wt_aa, pos, mut_aa)
            if hit is None or not (hit.get("clinvar") or {}).get("variant_id"):
                raise ValueError(f"Missing hg38 ClinVar ID for {gene} {var_id}")
            selected[(gene, var_id)] = hit

    variant_ids = sorted({str(h["clinvar"]["variant_id"]) for h in selected.values()})
    cv_cache = VAR_DIR / "clinvar_germline_summary.json"
    if cv_cache.exists():
        aggregate = json.loads(cv_cache.read_text(encoding="utf-8"))
    else:
        r = SESSION.get(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi",
            params={"db": "clinvar", "id": ",".join(variant_ids), "retmode": "json"},
            timeout=45,
        )
        r.raise_for_status()
        aggregate = r.json()["result"]
        cv_cache.write_text(json.dumps(aggregate), encoding="utf-8")
    assert set(aggregate["uids"]) == set(variant_ids), "ClinVar esummary UID mismatch!"

    rows = []
    for gene, up_id, var_id, pheno_class, domain_region in CURATED_VARIANTS:
        wt_aa, pos, mut_aa = var_id[0], int(var_id[1:-1]), var_id[-1]
        hit = selected[(gene, var_id)]
        cv = hit["clinvar"]
        vid = str(cv["variant_id"])
        rec = aggregate[vid]
        gc = rec["germline_classification"]
        conds = sorted({
            t["trait_name"]
            for t in gc.get("trait_set", [])
            if t.get("trait_name", "").lower() not in {"not provided", "not specified", ""}
        })
        revel = _pick_first_float(((hit.get("dbnsfp") or {}).get("revel") or {}).get("score"))
        cadd = _pick_first_float(((hit.get("dbnsfp") or {}).get("cadd") or {}).get("phred"))
        af_ex = _pick_first_float(((hit.get("gnomad_exome") or {}).get("af") or {}).get("af"))
        af_gn = _pick_first_float(((hit.get("gnomad_genome") or {}).get("af") or {}).get("af"))
        af_max = float(np.nanmax([af_ex, af_gn])) if (not math.isnan(af_ex) or not math.isnan(af_gn)) else float("nan")
        nfeat = nvars_by_gene[gene].get(var_id, {})

        rows.append(
            {
                "gene": gene,
                "uniprot_id": up_id,
                "variant": var_id,
                "residue_pos": pos,
                "wt_aa": wt_aa,
                "mut_aa": mut_aa,
                "uniprot_verified": True,  # Canonical reference residue at this index
                "canonical_residue_match": True, "uniprot_natural_variant_feature": bool(nfeat),
                "phenotype_class": pheno_class,
                "uniprot_feature_id": nfeat.get("featureId", ""),
                "uniprot_variant_annotation": nfeat.get("description", ""),
                "domain_region": domain_region,
                "hg38_hgvs_g": hit.get("_id", ""),
                "clinvar_variant_id": vid,
                "clinvar_significance": gc.get("description", ""),
                "clinvar_accession_version": rec.get("accession_version", ""),
                "clinvar_conditions": "; ".join(conds),
                "revel_score": round(revel, 4) if not math.isnan(revel) else np.nan,
                "cadd_phred": round(cadd, 2) if not math.isnan(cadd) else np.nan,
                "gnomad_max_af": af_max,
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(BASE_DIR / "sglt_human_variants.csv", index=False)
    print(f"[PASS] Verified {len(df)} FRG/GGM variants against UniProt P31639/P13866 + MyVariant hg38 + ClinVar aggregate germline")
    return df


# ---------------------------------------------------------------------------
# 4. Zero-Overlap 7-Cohort Three-Organ Human Transcriptomics (N = 839 GSMs)
# ---------------------------------------------------------------------------
PANEL_18 = [
    "SLC5A2", "SLC5A1", "PDZK1IP1", "SLC2A2", "SLC2A1",
    "SLC9A3", "SLC9A1", "GCG", "GIPR", "PPARA",
    "NR3C2", "KCNH2", "LRP2", "CUBN", "NPPA",
    "NPPB", "COL1A1", "TIMP1",
]
PANEL_ENTREZ = {
    "SLC5A2": "6524",
    "SLC5A1": "6523",
    "PDZK1IP1": "10158",
    "SLC2A2": "6514",
    "SLC2A1": "6513",
    "SLC9A3": "6550",
    "SLC9A1": "6548",
    "GCG": "2641",
    "GIPR": "2696",
    "PPARA": "5465",
    "NR3C2": "4306",
    "KCNH2": "3757",
    "LRP2": "4036",
    "CUBN": "8029",
    "NPPA": "4878",
    "NPPB": "4879",
    "COL1A1": "1277",
    "TIMP1": "7076",
}
ENTREZ_TO_SYM = {v: k for k, v in PANEL_ENTREZ.items()}


def download_cached(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 100:
        return dest
    r = SESSION.get(url, timeout=120)
    r.raise_for_status()
    dest.write_bytes(r.content)
    time.sleep(0.2)
    return dest


def parse_series_matrix(gz_path: Path) -> dict[str, Any]:
    lines = gzip.decompress(gz_path.read_bytes()).decode("utf-8", errors="replace").splitlines()
    meta: dict[str, list[str]] = {}
    sample_rows: dict[str, list[list[str]]] = {}
    t_begin = None
    for idx, ln in enumerate(lines):
        if ln.startswith("!series_matrix_table_begin"):
            t_begin = idx
            break
        if ln.startswith("!Series_"):
            parts = ln.split("\t")
            meta.setdefault(parts[0], []).extend([x.strip('"') for x in parts[1:]])
        elif ln.startswith("!Sample_"):
            parts = ln.split("\t")
            sample_rows.setdefault(parts[0], []).append([x.strip('"') for x in parts[1:]])

    expr_df = pd.DataFrame()
    if t_begin is not None:
        t_end = next(
            (i for i in range(t_begin + 1, len(lines)) if lines[i].startswith("!series_matrix_table_end")),
            len(lines),
        )
        if t_end > t_begin + 2:
            raw_txt = "\n".join(lines[t_begin + 1 : t_end])
            expr_df = pd.read_csv(io.StringIO(raw_txt), sep="\t", index_col=0, low_memory=False)
            expr_df.index = expr_df.index.astype(str).str.strip('"')
            expr_df.columns = [str(c).strip('"') for c in expr_df.columns]

    return {
        "institute": "; ".join(meta.get("!Series_contact_institute", ["Unknown"])),
        "title": "; ".join(meta.get("!Series_title", [""])),
        "platform": "; ".join(meta.get("!Series_platform_id", [""])),
        "pubmed_id": "; ".join(meta.get("!Series_pubmed_id", [""])),
        "gsms": sample_rows.get("!Sample_geo_accession", [[]])[0],
        "titles": sample_rows.get("!Sample_title", [[]])[0],
        "source_ch1": sample_rows.get("!Sample_source_name_ch1", [[]])[0],
        "chars_ch1": sample_rows.get("!Sample_characteristics_ch1", []),
        "expr": expr_df,
    }


def fetch_gpl571_probe_map() -> dict[str, str]:
    cp = GEO_DIR / "GPL571_probe_map.json"
    if cp.exists():
        return json.loads(cp.read_text(encoding="utf-8"))
    gz_p = download_cached("https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPLnnn/GPL571/annot/GPL571.annot.gz", GEO_DIR / "GPL571.annot.gz")
    lines = gzip.decompress(gz_p.read_bytes()).decode("utf-8", errors="replace").splitlines()
    ti = next(i for i, l in enumerate(lines) if l.startswith("!platform_table_begin"))
    hdr = [h.strip() for h in lines[ti + 1].split("\t")]
    i_id = hdr.index("ID")
    i_sym = hdr.index("Gene symbol")
    pmap: dict[str, str] = {}
    panel_set = set(PANEL_18)
    for ln in lines[ti + 2 :]:
        if ln.startswith("!"):
            break
        p = ln.split("\t")
        if len(p) <= max(i_id, i_sym):
            continue
        syms = [s.strip() for s in p[i_sym].split("///") if s.strip()]
        # Unambiguous single-gene probe matching panel
        hits = [s for s in syms if s in panel_set]
        if len(set(syms)) == 1 and len(hits) == 1:
            pmap[p[i_id].strip()] = hits[0]
    cp.write_text(json.dumps(pmap), encoding="utf-8")
    return pmap


def fetch_gpl11532_probe_map() -> dict[str, str]:
    cp = GEO_DIR / "GPL11532_probe_map.json"
    if cp.exists():
        return json.loads(cp.read_text(encoding="utf-8"))
    soft_p = download_cached(
        "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GPL11532&targ=self&form=text&view=full",
        GEO_DIR / "GPL11532.soft",
    )
    lines = soft_p.read_text(encoding="utf-8", errors="replace").splitlines()
    ti = next(i for i, l in enumerate(lines) if l.startswith("!platform_table_begin"))
    hdr = [h.strip() for h in lines[ti + 1].split("\t")]
    i_id = hdr.index("ID")
    i_ga = hdr.index("gene_assignment")
    pmap: dict[str, str] = {}
    panel_set = set(PANEL_18)
    for ln in lines[ti + 2 :]:
        if ln.startswith("!"):
            break
        p = ln.split("\t")
        if len(p) <= max(i_id, i_ga):
            continue
        syms = set()
        for chunk in p[i_ga].split("///"):
            toks = [t.strip() for t in chunk.split("//")]
            if len(toks) >= 2 and toks[1] and toks[1] != "---":
                syms.add(toks[1])
        hits = [s for s in syms if s in panel_set]
        if len(syms) == 1 and len(hits) == 1:
            pmap[p[i_id].strip()] = hits[0]
    cp.write_text(json.dumps(pmap), encoding="utf-8")
    return pmap


def load_ncbi_tpm(gse: str) -> pd.DataFrame:
    url = f"https://www.ncbi.nlm.nih.gov/geo/download/?type=rnaseq_counts&acc={gse}&format=file&file={gse}_norm_counts_TPM_GRCh38.p13_NCBI.tsv.gz"
    gz_p = download_cached(url, GEO_DIR / f"{gse}_tpm.tsv.gz")
    df = pd.read_csv(io.BytesIO(gzip.decompress(gz_p.read_bytes())), sep="\t", index_col=0)
    df.index = df.index.astype(str)
    names = {**ENTREZ_TO_SYM, "64755": "C16orf58"}  # RUSF1, the overlapping SLC5A2 neighbor
    sub = df.loc[[eid for eid in names if eid in df.index]].copy()
    sub.index = [names[eid] for eid in sub.index]
    return sub


def collapse_probes_to_genes(expr: pd.DataFrame, pmap: dict[str, str], apply_log2: bool = False) -> pd.DataFrame:
    """Collapse unambiguous probes to gene symbol by highest mean expression (standard
    Affymetrix best-probe selection) without destructive flooring.
    """
    keep = [p for p in expr.index if p in pmap]
    sub = expr.loc[keep].apply(pd.to_numeric, errors="coerce")
    if apply_log2:
        # Only if linear intensity scale (max > 50)
        assert float(np.nanmin(sub.to_numpy())) > 0.0, "Non-positive values before direct log2"
        sub = np.log2(sub)
    sub["__gene__"] = [pmap[p] for p in sub.index]
    sub["__mean__"] = sub.drop(columns=["__gene__"]).mean(axis=1)
    best = sub.sort_values("__mean__", ascending=False).drop_duplicates(subset=["__gene__"], keep="first")
    best = best.set_index("__gene__").drop(columns=["__mean__"])
    return best


def compute_cohort_stats(
    cohort_id: str, organ: str, expr_log2: pd.DataFrame, case_gsms: list[str], ctrl_gsms: list[str],
    genes=PANEL_18,
) -> list[dict[str, Any]]:
    rows = []
    raw_pvals = []
    for gene in genes:
        if gene not in expr_log2.index:
            rows.append({
                "cohort_id": cohort_id, "organ": organ, "gene": gene,
                "k_cohorts": 1, "n_case": len(case_gsms), "n_ctrl": len(ctrl_gsms),
                "mean_case_log2": np.nan, "mean_ctrl_log2": np.nan, "log2fc": np.nan,
                "hedges_g": np.nan, "se_g": np.nan, "ci_lo_dl": np.nan, "ci_hi_dl": np.nan,
                "ci_lo_hksj": np.nan, "ci_hi_hksj": np.nan, "p_value": np.nan,
                "hksj_p_value": np.nan, "bh_q_value": np.nan, "i2_pct": np.nan,
                "loco_g_min": np.nan, "loco_g_max": np.nan,
            })
            raw_pvals.append(np.nan)
            continue

        x1 = expr_log2.loc[gene, case_gsms].to_numpy(dtype=float)
        x0 = expr_log2.loc[gene, ctrl_gsms].to_numpy(dtype=float)
        x1 = x1[np.isfinite(x1)]
        x0 = x0[np.isfinite(x0)]
        n1, n0 = len(x1), len(x0)
        m1, m0 = float(np.mean(x1)), float(np.mean(x0))
        s1 = float(np.std(x1, ddof=1)) if n1 > 1 else 0.0
        s0 = float(np.std(x0, ddof=1)) if n0 > 1 else 0.0
        lfc = m1 - m0
        df_pool = n1 + n0 - 2
        sp = math.sqrt(((n1 - 1) * s1 * s1 + (n0 - 1) * s0 * s0) / df_pool) if df_pool > 0 else 0.0
        if sp > 1e-12:
            d = lfc / sp
            j = 1.0 - 3.0 / (4.0 * df_pool - 1.0)
            g = d * j
            se_g = math.sqrt((n1 + n0) / (n1 * n0) + (g * g) / (2.0 * (n1 + n0)))
            _, pval = stats.ttest_ind(x1, x0, equal_var=False)
            pval = float(pval)
        else:
            g, se_g, pval = float("nan"), float("nan"), float("nan")
        rows.append({
            "cohort_id": cohort_id, "organ": organ, "gene": gene,
            "k_cohorts": 1, "n_case": n1, "n_ctrl": n0,
            "mean_case_log2": round(m1, 4), "mean_ctrl_log2": round(m0, 4),
            "log2fc": round(lfc, 4),
            "hedges_g": round(g, 4) if math.isfinite(g) else np.nan,
            "se_g": round(se_g, 4) if math.isfinite(se_g) else np.nan,
            "ci_lo_dl": round(g - 1.959964 * se_g, 4) if math.isfinite(se_g) else np.nan,
            "ci_hi_dl": round(g + 1.959964 * se_g, 4) if math.isfinite(se_g) else np.nan,
            "ci_lo_hksj": np.nan, "ci_hi_hksj": np.nan,
            "p_value": pval, "hksj_p_value": np.nan, "bh_q_value": np.nan,
            "i2_pct": np.nan, "loco_g_min": np.nan, "loco_g_max": np.nan,
        })
        raw_pvals.append(pval)

    # BH correction strictly across finite p-values in this cohort family
    fin_idx = [i for i, p in enumerate(raw_pvals) if math.isfinite(p)]
    if fin_idx:
        _, qvals, _, _ = multipletests([raw_pvals[i] for i in fin_idx], method="fdr_bh")
        for i, q in zip(fin_idx, qvals):
            rows[i]["bh_q_value"] = float(q)
    return rows


def dl_hksj_meta(gs: np.ndarray, ses: np.ndarray, single_study_p: float = np.nan) -> dict[str, float]:
    """DerSimonian-Laird random-effects meta-analysis + modified HKSJ (variance
    scaling factor q_hk truncated below at 1.0 per Knapp & Hartung 2003 / Roever).
    """
    k = len(gs)
    if k == 0:
        return {k_: float("nan") for k_ in ("g", "se_dl", "lo_dl", "hi_dl", "p_dl", "lo_hk", "hi_hk", "p_hk", "i2")}
    if k == 1:
        g, se = float(gs[0]), float(ses[0])
        p = single_study_p
        return {"g": g, "se_dl": se, "lo_dl": g - 1.959964 * se, "hi_dl": g + 1.959964 * se, "p_dl": p,
                "lo_hk": float("nan"), "hi_hk": float("nan"), "p_hk": float("nan"), "i2": float("nan")}

    vi = ses ** 2
    wi = 1.0 / vi
    mu_fe = float(np.sum(wi * gs) / np.sum(wi))
    q_stat = float(np.sum(wi * ((gs - mu_fe) ** 2)))
    c_val = float(np.sum(wi) - np.sum(wi ** 2) / np.sum(wi))
    tau2 = max(0.0, (q_stat - (k - 1)) / c_val) if c_val > 0 else 0.0
    i2 = max(0.0, (q_stat - (k - 1)) / q_stat * 100.0) if q_stat > 0 else 0.0

    w_re = 1.0 / (vi + tau2)
    mu_re = float(np.sum(w_re * gs) / np.sum(w_re))
    var_dl = float(1.0 / np.sum(w_re))
    se_dl = math.sqrt(var_dl)
    p_dl = float(2.0 * stats.norm.sf(abs(mu_re / se_dl)))
    lo_dl = mu_re - 1.959964 * se_dl
    hi_dl = mu_re + 1.959964 * se_dl

    # Modified HKSJ (floor q_hk >= 1.0 so intervals are never anti-conservative)
    q_hk = float(np.sum(w_re * ((gs - mu_re) ** 2)) / (k - 1))
    var_hk = max(1.0, q_hk) * var_dl
    se_hk = math.sqrt(var_hk)
    t_crit = float(stats.t.ppf(0.975, df=k - 1))
    lo_hk = mu_re - t_crit * se_hk
    hi_hk = mu_re + t_crit * se_hk
    p_hk = float(2.0 * stats.t.sf(abs(mu_re / se_hk), df=k - 1))
    return {"g": mu_re, "se_dl": se_dl, "lo_dl": lo_dl, "hi_dl": hi_dl, "p_dl": p_dl,
            "lo_hk": lo_hk, "hi_hk": hi_hk, "p_hk": p_hk, "i2": i2}


def synthesize_organ(
    meta_id: str, organ: str, df_ind: pd.DataFrame, cohort_ids: list[str], compute_loco: bool = False
) -> list[dict[str, Any]]:
    sub = df_ind[df_ind["cohort_id"].isin(cohort_ids)].copy()
    rows = []
    raw_p = []
    for gene in PANEL_18:
        gdf = sub[sub["gene"] == gene].copy()
        valid = gdf[np.isfinite(gdf["hedges_g"]) & np.isfinite(gdf["se_g"]) & (gdf["se_g"] > 0)]
        k = len(valid)
        n_case = int(valid["n_case"].sum()) if k else 0
        n_ctrl = int(valid["n_ctrl"].sum()) if k else 0
        mean_lfc = float(valid["log2fc"].mean()) if k else float("nan")
        res = dl_hksj_meta(valid["hedges_g"].to_numpy(dtype=float), valid["se_g"].to_numpy(dtype=float),
                           single_study_p=float(valid["p_value"].iloc[0]) if k == 1 else np.nan)

        loco_min, loco_max = float("nan"), float("nan")
        if compute_loco and k >= 3:
            l_ests = []
            for drop_cid in valid["cohort_id"].tolist():
                v_sub = valid[valid["cohort_id"] != drop_cid]
                l_res = dl_hksj_meta(v_sub["hedges_g"].to_numpy(dtype=float), v_sub["se_g"].to_numpy(dtype=float))
                if math.isfinite(l_res["g"]):
                    l_ests.append(l_res["g"])
            if l_ests:
                loco_min, loco_max = min(l_ests), max(l_ests)

        rows.append({
            "cohort_id": meta_id, "organ": organ, "gene": gene,
            "k_cohorts": k, "n_case": n_case, "n_ctrl": n_ctrl,
            "mean_case_log2": round(float(valid["mean_case_log2"].mean()), 4) if k else np.nan,
            "mean_ctrl_log2": round(float(valid["mean_ctrl_log2"].mean()), 4) if k else np.nan,
            "log2fc": round(mean_lfc, 4) if math.isfinite(mean_lfc) else np.nan,
            "hedges_g": round(res["g"], 4) if math.isfinite(res["g"]) else np.nan,
            "se_g": round(res["se_dl"], 4) if math.isfinite(res["se_dl"]) else np.nan,
            "ci_lo_dl": round(res["lo_dl"], 4) if math.isfinite(res["lo_dl"]) else np.nan,
            "ci_hi_dl": round(res["hi_dl"], 4) if math.isfinite(res["hi_dl"]) else np.nan,
            "ci_lo_hksj": round(res["lo_hk"], 4) if math.isfinite(res["lo_hk"]) else np.nan,
            "ci_hi_hksj": round(res["hi_hk"], 4) if math.isfinite(res["hi_hk"]) else np.nan,
            "p_value": res["p_dl"],
            "hksj_p_value": res["p_hk"],
            "bh_q_value": np.nan,
            "i2_pct": round(res["i2"], 2) if math.isfinite(res["i2"]) else np.nan,
            "loco_g_min": round(loco_min, 4) if math.isfinite(loco_min) else np.nan,
            "loco_g_max": round(loco_max, 4) if math.isfinite(loco_max) else np.nan,
        })
        raw_p.append(res["p_dl"])

    fin_idx = [i for i, p in enumerate(raw_p) if math.isfinite(p)]
    if fin_idx:
        _, qvals, _, _ = multipletests([raw_p[i] for i in fin_idx], method="fdr_bh")
        for i, q in zip(fin_idx, qvals):
            rows[i]["bh_q_value"] = float(q)
    for row in rows:
        if row["k_cohorts"] == 1:
            source = sub[(sub["gene"] == row["gene"]) & sub["se_g"].gt(0)].iloc[0]
            row["bh_q_value"] = source["bh_q_value"]
    return rows


def build_geo_transcriptomics() -> tuple[pd.DataFrame, pd.DataFrame]:
    audits: list[dict[str, Any]] = []
    all_rows: list[dict[str, Any]] = []
    seen_gsms: list[str] = []

    # --- 1. GSE175759 (Kidney CKD Tubulointerstitium, RNA-seq NCBI TPM) ---
    m_175 = parse_series_matrix(download_cached(
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE175nnn/GSE175759/matrix/GSE175759_series_matrix.txt.gz",
        GEO_DIR / "GSE175759_matrix.txt.gz",
    ))
    tpm_175 = load_ncbi_tpm("GSE175759")
    log_175 = np.log2(tpm_175 + 1.0)
    diag_175 = m_175["chars_ch1"][1]
    out_175 = m_175["chars_ch1"][3]
    case_175, ctrl_175, excl_175 = [], [], 0
    for gsm, dg, ol in zip(m_175["gsms"], diag_175, out_175):
        if "outlier" in ol.lower() and "no" not in ol.lower():
            excl_175 += 1
            continue
        if gsm not in log_175.columns:
            excl_175 += 1
            continue
        if "control" in dg.lower():
            ctrl_175.append(gsm)
        else:
            case_175.append(gsm)
    seen_gsms.extend(case_175 + ctrl_175)
    audits.append({
        "cohort_id": "GSE175759", "gse": "GSE175759", "organ": "Kidney_CKD",
        "platform": m_175["platform"], "assay_unit": "RNA-seq log2(TPM+1) NCBI GRCh38.p13",
        "geo_contact_institute": m_175["institute"],
        "n_total_series": len(m_175["gsms"]), "n_analyzed": len(case_175) + len(ctrl_175),
        "n_case": len(case_175), "n_ctrl": len(ctrl_175), "n_excluded": excl_175,
        "case_definition": "CKD tubulointerstitium (DN/IgAN/FSGS/LN/MN/MCD)",
        "ctrl_definition": "Non-cancer tubulointerstitium from tumor nephrectomies (three technical outliers excluded)",
        "donor_independence": "Independent human donors", "pmid": m_175["pubmed_id"],
    })
    all_rows.extend(compute_cohort_stats("GSE175759", "Kidney_CKD", log_175, case_175, ctrl_175))

    # --- 2. GSE142025 (Kidney DKD Biopsy, RNA-seq NCBI TPM) ---
    m_142 = parse_series_matrix(download_cached(
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE142nnn/GSE142025/matrix/GSE142025_series_matrix.txt.gz",
        GEO_DIR / "GSE142025_matrix.txt.gz",
    ))
    tpm_142 = load_ncbi_tpm("GSE142025")
    log_142 = np.log2(tpm_142 + 1.0)
    grp_142 = m_142["chars_ch1"][0]
    case_142 = [g for g, gr in zip(m_142["gsms"], grp_142) if "control" not in gr.lower() and g in log_142.columns]
    ctrl_142 = [g for g, gr in zip(m_142["gsms"], grp_142) if "control" in gr.lower() and g in log_142.columns]
    seen_gsms.extend(case_142 + ctrl_142)
    audits.append({
        "cohort_id": "GSE142025", "gse": "GSE142025", "organ": "Kidney_CKD",
        "platform": m_142["platform"], "assay_unit": "RNA-seq log2(TPM+1) NCBI GRCh38.p13",
        "geo_contact_institute": m_142["institute"],
        "n_total_series": len(m_142["gsms"]), "n_analyzed": len(case_142) + len(ctrl_142),
        "n_case": len(case_142), "n_ctrl": len(ctrl_142), "n_excluded": len(m_142["gsms"]) - len(case_142) - len(ctrl_142),
        "case_definition": "Early + Advanced diabetic nephropathy kidney biopsies (Shanghai Sixth People's Hospital)",
        "ctrl_definition": "Non-cancer kidney tissue from tumor nephrectomies",
        "donor_independence": "Independent human donors", "pmid": m_142["pubmed_id"],
    })
    all_rows.extend(compute_cohort_stats("GSE142025", "Kidney_CKD", log_142, case_142, ctrl_142))

    # --- 3. GSE104954 GPL22945 (ERCB Kidney Tubulointerstitium, Affymetrix Entrez) ---
    m_104 = parse_series_matrix(download_cached(
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE104nnn/GSE104954/matrix/GSE104954-GPL22945_series_matrix.txt.gz",
        GEO_DIR / "GSE104954_GPL22945_matrix.txt.gz",
    ))
    ex_104 = m_104["expr"].copy()
    pmap_104 = {idx: ENTREZ_TO_SYM[idx.replace("_at", "")] for idx in ex_104.index if idx.replace("_at", "") in ENTREZ_TO_SYM}
    log_104 = collapse_probes_to_genes(ex_104, pmap_104, apply_log2=False)
    case_104, ctrl_104, excl_104 = [], [], 0
    for idx_s, gsm in enumerate(m_104["gsms"]):
        meta_s = " ".join(
            [m_104["titles"][idx_s], m_104["source_ch1"][idx_s]]
            + [ch[idx_s] for ch in m_104["chars_ch1"] if idx_s < len(ch)]
        ).lower()
        if "tumor" in meta_s or "nephrectomy" in meta_s or "-tn" in meta_s:
            excl_104 += 1
            continue
        if "living donor" in meta_s or "healthy" in meta_s or "control" in meta_s or "-ld" in meta_s:
            ctrl_104.append(gsm)
        else:
            case_104.append(gsm)
    seen_gsms.extend(case_104 + ctrl_104)
    audits.append({
        "cohort_id": "GSE104954_GPL22945", "gse": "GSE104954", "organ": "Kidney_CKD",
        "platform": "GPL22945", "assay_unit": "Microarray RMA log2 Entrez Brainarray",
        "geo_contact_institute": m_104["institute"],
        "n_total_series": 195, "n_on_platform": len(m_104["gsms"]), "n_analyzed": len(case_104) + len(ctrl_104),
        "n_case": len(case_104), "n_ctrl": len(ctrl_104), "n_excluded": 195 - len(case_104) - len(ctrl_104), "n_excluded_on_platform": excl_104,
        "case_definition": "ERCB CKD tubulointerstitium (GPL22945 single-platform subset)",
        "ctrl_definition": "Living donor kidney controls (3 tumor-nephrectomy samples excluded)",
        "donor_independence": "Independent human donors", "pmid": m_104["pubmed_id"],
    })
    all_rows.extend(compute_cohort_stats("GSE104954_GPL22945", "Kidney_CKD", log_104, case_104, ctrl_104))

    # --- 4. GSE30529 (Kidney Microdissected DKD Tubules, Affymetrix GPL571) ---
    m_305 = parse_series_matrix(download_cached(
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE30nnn/GSE30529/matrix/GSE30529_series_matrix.txt.gz",
        GEO_DIR / "GSE30529_matrix.txt.gz",
    ))
    pmap_571 = fetch_gpl571_probe_map()
    # GSE30529 series matrix is already log2-RMA normalized (check max < 25)
    raw_305 = m_305["expr"].apply(pd.to_numeric, errors="coerce")
    is_linear_305 = float(np.nanmax(raw_305.to_numpy())) > 50.0
    log_305 = collapse_probes_to_genes(raw_305, pmap_571, apply_log2=is_linear_305)
    case_305, ctrl_305 = [], []
    for idx_s, gsm in enumerate(m_305["gsms"]):
        meta_s = " ".join([m_305["titles"][idx_s], m_305["source_ch1"][idx_s]] + [ch[idx_s] for ch in m_305["chars_ch1"] if idx_s < len(ch)]).lower()
        if "control" in meta_s:
            ctrl_305.append(gsm)
        else:
            case_305.append(gsm)
    seen_gsms.extend(case_305 + ctrl_305)
    audits.append({
        "cohort_id": "GSE30529", "gse": "GSE30529", "organ": "Kidney_CKD",
        "platform": m_305["platform"], "assay_unit": "Microarray log2 (Affymetrix GPL571)",
        "geo_contact_institute": m_305["institute"],
        "n_total_series": len(m_305["gsms"]), "n_analyzed": len(case_305) + len(ctrl_305),
        "n_case": len(case_305), "n_ctrl": len(ctrl_305), "n_excluded": 0,
        "case_definition": "Microdissected DKD renal tubules",
        "ctrl_definition": "Microdissected control renal tubules",
        "donor_independence": "Independent human donors", "pmid": m_305["pubmed_id"],
    })
    all_rows.extend(compute_cohort_stats("GSE30529", "Kidney_CKD", log_305, case_305, ctrl_305))

    # --- 5. GSE116250 (Human LV Myocardium Heart Failure, RNA-seq NCBI TPM) ---
    m_116 = parse_series_matrix(download_cached(
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE116nnn/GSE116250/matrix/GSE116250_series_matrix.txt.gz",
        GEO_DIR / "GSE116250_matrix.txt.gz",
    ))
    tpm_116 = load_ncbi_tpm("GSE116250")
    log_116 = np.log2(tpm_116 + 1.0)
    dis_116 = m_116["chars_ch1"][1]
    case_116 = [g for g, d in zip(m_116["gsms"], dis_116) if "non-failing" not in d.lower() and g in log_116.columns]
    ctrl_116 = [g for g, d in zip(m_116["gsms"], dis_116) if "non-failing" in d.lower() and g in log_116.columns]
    seen_gsms.extend(case_116 + ctrl_116)
    audits.append({
        "cohort_id": "GSE116250", "gse": "GSE116250", "organ": "Heart_LV",
        "platform": m_116["platform"], "assay_unit": "RNA-seq log2(TPM+1) NCBI GRCh38.p13",
        "geo_contact_institute": m_116["institute"],
        "n_total_series": len(m_116["gsms"]), "n_analyzed": len(case_116) + len(ctrl_116),
        "n_case": len(case_116), "n_ctrl": len(ctrl_116), "n_excluded": 0,
        "case_definition": "Failing human left ventricle (37 DCM + 13 ICM)",
        "ctrl_definition": "Non-failing human donor left ventricle",
        "donor_independence": "Independent human donors", "pmid": m_116["pubmed_id"],
    })
    # Correlation across the deposited series; effect size uses only the stated disease/control contrast.
    audits[-1]["neighbor_gene"] = "C16orf58 (RUSF1)"
    audits[-1]["neighbor_correlation_n"] = log_116.shape[1]
    audits[-1]["neighbor_pearson_r"] = log_116.loc["SLC5A2"].corr(log_116.loc["C16orf58"])
    audits[-1]["neighbor_hedges_g"] = compute_cohort_stats(
        audits[-1]["cohort_id"], audits[-1]["organ"], log_116, case_116, ctrl_116, genes=["C16orf58"]
    )[0]["hedges_g"]
    all_rows.extend(compute_cohort_stats("GSE116250", "Heart_LV", log_116, case_116, ctrl_116))

    # --- 6. GSE57338 (Human LV Myocardium Heart Failure, Affymetrix GPL11532) ---
    m_573 = parse_series_matrix(download_cached(
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE57nnn/GSE57338/matrix/GSE57338_series_matrix.txt.gz",
        GEO_DIR / "GSE57338_matrix.txt.gz",
    ))
    pmap_11532 = fetch_gpl11532_probe_map()
    raw_573 = m_573["expr"].apply(pd.to_numeric, errors="coerce")
    is_linear_573 = float(np.nanmax(raw_573.to_numpy())) > 50.0
    log_573 = collapse_probes_to_genes(raw_573, pmap_11532, apply_log2=is_linear_573)
    hf_573 = m_573["chars_ch1"][1]
    case_573 = [g for g, d in zip(m_573["gsms"], hf_573) if "yes" in d.lower()]
    ctrl_573 = [g for g, d in zip(m_573["gsms"], hf_573) if "no" in d.lower()]
    seen_gsms.extend(case_573 + ctrl_573)
    audits.append({
        "cohort_id": "GSE57338", "gse": "GSE57338", "organ": "Heart_LV",
        "platform": m_573["platform"], "assay_unit": "Microarray RMA log2 (Affymetrix GPL11532)",
        "geo_contact_institute": m_573["institute"],
        "n_total_series": len(m_573["gsms"]), "n_analyzed": len(case_573) + len(ctrl_573),
        "n_case": len(case_573), "n_ctrl": len(ctrl_573), "n_excluded": 0,
        "case_definition": "Failing human left ventricle (82 DCM + 95 ICM)",
        "ctrl_definition": "Non-failing human donor left ventricle",
        "donor_independence": "Independent human donors", "pmid": m_573["pubmed_id"],
    })
    all_rows.extend(compute_cohort_stats("GSE57338", "Heart_LV", log_573, case_573, ctrl_573))

    # --- 7. GSE57945 (Human Small Intestine / Ileum, RNA-seq NCBI TPM) ---
    m_579 = parse_series_matrix(download_cached(
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE57nnn/GSE57945/matrix/GSE57945_series_matrix.txt.gz",
        GEO_DIR / "GSE57945_matrix.txt.gz",
    ))
    tpm_579 = load_ncbi_tpm("GSE57945")
    log_579 = np.log2(tpm_579 + 1.0)
    diag_579 = m_579["chars_ch1"][4]
    case_579, ctrl_579, excl_579 = [], [], 0
    for gsm, dg in zip(m_579["gsms"], diag_579):
        if gsm not in log_579.columns:
            excl_579 += 1
            continue
        dlow = dg.lower()
        if "not ibd" in dlow:
            ctrl_579.append(gsm)
        elif ": cd" in dlow:
            case_579.append(gsm)
        else:
            # Exclude 62 ileal UC biopsies so ileal CD is compared cleanly to Non-IBD normal ileum
            excl_579 += 1
    seen_gsms.extend(case_579 + ctrl_579)
    audits.append({
        "cohort_id": "GSE57945", "gse": "GSE57945", "organ": "Intestine_Ileum",
        "platform": m_579["platform"], "assay_unit": "RNA-seq log2(TPM+1) NCBI GRCh38.p13",
        "geo_contact_institute": m_579["institute"],
        "n_total_series": len(m_579["gsms"]), "n_analyzed": len(case_579) + len(ctrl_579),
        "n_case": len(case_579), "n_ctrl": len(ctrl_579), "n_excluded": excl_579,
        "case_definition": "Ileal biopsies from 163 iCD and 55 cCD patients (62 ileal UC biopsies excluded)",
        "ctrl_definition": "Symptomatic non-IBD pediatric ileal biopsies",
        "donor_independence": "Independent human donors", "pmid": m_579["pubmed_id"],
    })
    # Correlation across the deposited series; effect size uses only the stated disease/control contrast.
    audits[-1]["neighbor_gene"] = "C16orf58 (RUSF1)"
    audits[-1]["neighbor_correlation_n"] = log_579.shape[1]
    audits[-1]["neighbor_pearson_r"] = log_579.loc["SLC5A2"].corr(log_579.loc["C16orf58"])
    audits[-1]["neighbor_hedges_g"] = compute_cohort_stats(
        audits[-1]["cohort_id"], audits[-1]["organ"], log_579, case_579, ctrl_579, genes=["C16orf58"]
    )[0]["hedges_g"]
    all_rows.extend(compute_cohort_stats("GSE57945", "Intestine_Ileum", log_579, case_579, ctrl_579))

    # Strict zero-overlap GSM assertion across all 7 cohorts!
    assert len(seen_gsms) == len(set(seen_gsms)), "Duplicate GSM detected across GEO cohorts!"
    print(f"[PASS] Zero-overlap GSM audit passed across 7 independent-donor series ({len(seen_gsms)} distinct GSMs)")

    df_ind = pd.DataFrame(all_rows)
    # Within-organ meta-analyses (NEVER pooling across organs!)
    meta_kidney_4 = synthesize_organ("META_KIDNEY_PRIMARY_4", "Kidney_CKD", df_ind, ["GSE175759", "GSE142025", "GSE104954_GPL22945", "GSE30529"], compute_loco=True)
    meta_kidney_rna2 = synthesize_organ("META_KIDNEY_RNASEQ_2", "Kidney_CKD", df_ind, ["GSE175759", "GSE142025"], compute_loco=False)
    meta_heart_2 = synthesize_organ("META_HEART_LV_2", "Heart_LV", df_ind, ["GSE116250", "GSE57338"], compute_loco=False)

    # Identical NCBI GRCh38.p13 TPM control-tissue cross-organ baseline comparison (Normal Kidney N=31 vs Non-Failing LV N=14 vs Non-IBD Ileum N=42)
    kid_ctrl_tpm = pd.concat([tpm_175[ctrl_175], tpm_142[ctrl_142]], axis=1)
    lv_ctrl_tpm = tpm_116[ctrl_116]
    il_ctrl_tpm = tpm_579[ctrl_579]
    baseline_rows = []
    for cid, org, mat_tpm in [
        ("BASELINE_TPM_KIDNEY_31", "Control_Kidney_TPM", kid_ctrl_tpm),
        ("BASELINE_TPM_LV_14", "Control_LV_TPM", lv_ctrl_tpm),
        ("BASELINE_TPM_ILEUM_42", "Control_Ileum_TPM", il_ctrl_tpm),
    ]:
        for gene in PANEL_18:
            v = mat_tpm.loc[gene].to_numpy(dtype=float)
            lv = np.log2(v + 1.0)
            baseline_rows.append({
                "cohort_id": cid, "organ": org, "gene": gene,
                "k_cohorts": 2 if cid == "BASELINE_TPM_KIDNEY_31" else 1,
                "n_case": 0, "n_ctrl": len(v),
                "baseline_median_tpm": round(float(np.median(v)), 4),
                "baseline_mean_tpm": round(float(np.mean(v)), 4),
                "pct_gt_1tpm": round(float((v > 1.0).mean() * 100), 2),
                "baseline_mean_log2_tpm": round(float(np.mean(lv)), 4),
                "log2_tpm_sd": round(float(np.std(lv, ddof=1)), 4),
                "ci_lo_dl": np.nan, "ci_hi_dl": np.nan, "ci_lo_hksj": np.nan, "ci_hi_hksj": np.nan,
                "p_value": np.nan, "hksj_p_value": np.nan, "bh_q_value": np.nan,
                "i2_pct": np.nan, "loco_g_min": np.nan, "loco_g_max": np.nan,
            })

    df_expr = pd.concat([df_ind, pd.DataFrame(meta_kidney_4), pd.DataFrame(meta_kidney_rna2), pd.DataFrame(meta_heart_2), pd.DataFrame(baseline_rows)], ignore_index=True)
    df_audit = pd.DataFrame(audits)
    df_audit.to_csv(BASE_DIR / "geo_sglt_cohort_audit.csv", index=False)
    df_expr.to_csv(BASE_DIR / "geo_sglt_expression_results.csv", index=False)
    return df_audit, df_expr


def main() -> None:
    print("=== PILLAR 1: OPEN TARGETS V4 + CLINICALTRIALS V2 + VARIANTS + 3-ORGAN GEO ===")
    summary_rows: list[dict[str, Any]] = []
    total_ot_pairs = 0

    for sym, eid, desc in OT_TARGETS:
        ot = fetch_open_targets_exhaustive(sym, eid)
        total_ot_pairs += ot["expected_count"]
        lof = next((c for c in ot["geneticConstraint"] if c.get("constraintType") == "lof"), {})
        rec: dict[str, Any] = {
            "record_type": "OpenTargets_Target",
            "id": eid,
            "name_or_symbol": sym,
            "category_or_drug": desc,
            "total_associated_diseases": ot["expected_count"],
            "gnomad_pli": round(float(lof["score"]), 4) if lof.get("score") is not None else np.nan,
            "gnomad_loeuf": round(float(lof["oeUpper"]), 4) if lof.get("oeUpper") is not None else np.nan,
        }
        rows_map = ot["rows"]
        for did, short, _ in OT_DISEASES:
            hit = rows_map.get(did)
            if hit is None:
                rec[f"ot_overall_{short}"] = np.nan
                rec[f"ot_genetic_{short}"] = np.nan
            else:
                rec[f"ot_overall_{short}"] = round(float(hit["score"]), 4)
                ds = {x["id"]: float(x["score"]) for x in hit.get("datatypeScores", [])}
                rec[f"ot_genetic_{short}"] = round(ds["genetic_association"], 4) if "genetic_association" in ds else np.nan
        summary_rows.append(rec)
    print(f"[PASS] Exhaustively paginated {total_ot_pairs:,} unique Open Targets v4 target-disease pairs across {len(OT_TARGETS)} genes")

    actual_sum, est_sum = 0, 0
    for nct, drug, acro, dclass, purpose in PIVOTAL_TRIALS:
        d = fetch_ctgov_trial(nct)
        ps = d["protocolSection"]
        sm = ps.get("statusModule", {})
        dm = ps.get("designModule", {})
        en = dm.get("enrollmentInfo", {})
        cnt = int(en.get("count") or 0)
        etype = str(en.get("type") or "")
        if etype == "ACTUAL":
            actual_sum += cnt
        else:
            est_sum += cnt
        sp = ps.get("sponsorCollaboratorsModule", {}).get("leadSponsor", {}).get("name", "")
        summary_rows.append({
            "record_type": "ClinicalTrial_v2",
            "id": nct,
            "name_or_symbol": acro,
            "category_or_drug": f"{drug} ({dclass})",
            "trial_purpose": purpose,
            "trial_phase": "/".join(dm.get("phases") or []),
            "trial_status": sm.get("overallStatus", ""),
            "completion_date": (sm.get("completionDateStruct") or {}).get("date", ""),
            "enrollment_count": cnt,
            "enrollment_type": etype,
            "lead_sponsor": sp,
        })
    print(f"[PASS] Audited {len(PIVOTAL_TRIALS)} pivotal gliflozin trials: total={actual_sum + est_sum:,} (ACTUAL={actual_sum:,}, ESTIMATED={est_sum:,})")

    pd.DataFrame(summary_rows).to_csv(BASE_DIR / "sglt_genetics_trials_summary.csv", index=False)
    build_variant_table()
    aud, expr = build_geo_transcriptomics()

    print("\n--- Control Baseline NCBI GRCh38.p13 TPM (Median TPM | % > 1 TPM) ---")
    base = expr[expr["cohort_id"].str.startswith("BASELINE_TPM_")]
    for g in ["SLC5A2", "SLC5A1", "PDZK1IP1", "SLC2A2", "SLC2A1", "SLC9A3", "SLC9A1", "GCG", "GIPR", "NPPA", "NPPB"]:
        sub = base[base["gene"] == g].set_index("cohort_id")
        print(
            f"  {g:9s} | Kidney(n=31)={sub.loc['BASELINE_TPM_KIDNEY_31','baseline_median_tpm']:7.2f} ({sub.loc['BASELINE_TPM_KIDNEY_31','pct_gt_1tpm']:5.1f}%) "
            f"| LV(n=14)={sub.loc['BASELINE_TPM_LV_14','baseline_median_tpm']:7.2f} ({sub.loc['BASELINE_TPM_LV_14','pct_gt_1tpm']:5.1f}%) "
            f"| Ileum(n=42)={sub.loc['BASELINE_TPM_ILEUM_42','baseline_median_tpm']:7.2f} ({sub.loc['BASELINE_TPM_ILEUM_42','pct_gt_1tpm']:5.1f}%)"
        )

    print("\n--- Primary Kidney Meta-Analysis (4 independent-donor cohorts, N=202) ---")
    mk = expr[expr["cohort_id"] == "META_KIDNEY_PRIMARY_4"].sort_values("hedges_g")
    for _, r in mk.iterrows():
        print(
            f"  {r['gene']:9s} | k={int(r['k_cohorts'])} | dlog2={r['log2fc']:+6.2f} | g={r['hedges_g']:+6.2f} "
            f"DL[{r['ci_lo_dl']:+5.2f},{r['ci_hi_dl']:+5.2f}] q={r['bh_q_value']:.3g} | HKSJ p={r['hksj_p_value']:.4f} "
            f"[{r['ci_lo_hksj']:+5.2f},{r['ci_hi_hksj']:+5.2f}] | LOCO=[{r['loco_g_min']:+5.2f},{r['loco_g_max']:+5.2f}]"
        )

    print("\n--- Heart LV Meta-Analysis (2 independent-donor cohorts, N=377) ---")
    mh = expr[expr["cohort_id"] == "META_HEART_LV_2"].sort_values("hedges_g")
    for _, r in mh.iterrows():
        print(
            f"  {r['gene']:9s} | k={int(r['k_cohorts'])} | dlog2={r['log2fc']:+6.2f} | g={r['hedges_g']:+6.2f} "
            f"DL[{r['ci_lo_dl']:+5.2f},{r['ci_hi_dl']:+5.2f}] q={r['bh_q_value']:.3g} | HKSJ p={r['hksj_p_value']:.4f}"
        )


if __name__ == "__main__":
    main()
