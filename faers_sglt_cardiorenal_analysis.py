#!/usr/bin/env python3
"""Pillar 2: Official FDA FAERS Quarterly ASCII (2025Q3-2026Q3) Dual SGLT1/SGLT2
vs. Selective SGLT2 Inhibitor Pharmacovigilance, plus 2026 Innovator DailyMed
SPL XML & Official FDA Drugs@FDA Audit.

Executes:
1. Embedded production unit-test suite exercising the exact streaming ZIP reader on
   synthetic multi-quarter FAERS archives ($-delimited DEMO/DRUG/INDI/REAC/OUTC/THER/DELETE):
   - 3-tier DELETE case accounting (unique DELETE IDs, matched DEMO IDs, removed DEMO rows)
   - Latest-(CASEVERSION, PRIMARYID) deduplication per CASEID across quarters
   - Whole-token single-agent drug isolation excluding fixed-dose combinations
     (SYNJARDY, XIGDUO, INVOKAMET, GLYXAMBI, QTERN, TRIJARDY, slash/plus combos)
   - 5-category ISO 3166-1 alpha-2 country classification preserving 'NA' (Namibia) as
     Known_NonUS, separating supranational 'EU', and flagging unassigned codes
   - Strict Primary-Suspect (ROLE_COD == 'PS') DRUG_SEQ linkage for BOTH INDI and THER
     (strictly omitting FDA_DT fallbacks; never labeling duration as clinical onset)
   - Self-co-medication exclusion unit test (PS drug never counted as its own co-med)
   - >85% missing-sex collinearity/positivity guard unit test
   - ALL-parameter GLM separation guard unit test (nuisance covariate quasi-separation)
   - OpenFDA HTTP/JSON error-handling unit test (NOT_FOUND -> 0 vs RuntimeError)
   - Negation-aware SPL parsing unit test (FARXIGA "No dosing adjustments required")
2. Official FDA Drugs@FDA bulk archive & negation-aware 2026 Innovator DailyMed SPL XML
   audit across the four FDA-approved gliflozins studied:
   - INPEFA    (Sotagliflozin, NDA216203, Lexicon Pharmaceuticals, Nov 26, 2026 SPL)
   - JARDIANCE (Empagliflozin, NDA204629, Boehringer Ingelheim, Nov 13, 2026 SPL)
   - FARXIGA   (Dapagliflozin, NDA202293, AstraZeneca, Sep 11, 2026 SPL)
   - INVOKANA  (Canagliflozin, NDA204042, Janssen Pharmaceuticals, Jun 15, 2026 SPL)
3. Official 5-quarter FDA FAERS Quarterly ASCII (2025Q3-2026Q3; auto-downloads from
   https://fis.fda.gov/content/Exports/faers_ascii_{q}.zip whenever absent):
   - Four mutually exclusive single-agent PS arms (Sotagliflozin, Canagliflozin,
     Empagliflozin, Dapagliflozin) plus non-overlapping Selective_SGLT2_Pooled
     (Empagliflozin + Dapagliflozin) across 15 explicit (Pure PT) & [Composite]
     endpoints and 8 reporting/indication strata (Global_PS, HCP_Only,
     Heart_Failure_Restricted, CKD_Restricted, T2DM_Restricted, US_REPORTER,
     Known_NonUS_REPORTER, Age_Ge60)
   - Separation-pruned multivariable binomial IRLS GLMs (tol=1e-10, max |grad| < 1e-6,
     ALL-parameter max |beta| < 15.0 & max SE < 10.0, EPV < 5 audit flagging,
     exact Gamma(0.5, 0.5) IC025, per contrast x stratum BH-FDR)
   - Within-arm co-medication calibration inside Empagliflozin, Dapagliflozin, and
     Selective_SGLT2_Pooled (Loop Diuretics, Insulin, RAASi, GLP-1RAs vs. 3 true
     non-interacting negative controls: Levothyroxine, Atorvastatin, Pantoprazole)
     PLUS explicit multiplicative DDI interaction GLMs (exposure + comed + exposure:comed)
   - Strictly PS DRUG_SEQ-linked THER duration forensics.

Tracked CSV outputs:
- fda_sglt_label_comparison.csv
- faers_sglt_cohort_audit.csv
- faers_sglt_results.csv
- faers_sglt_combo_benchmark.csv
- faers_sglt_multivariable_audit.csv
- faers_sglt_durations.csv
"""

from __future__ import annotations

import datetime as dt
import json
import math
import re
import tempfile
import time
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.multitest import multipletests

BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / ".cache"
FAERS_DIR = CACHE_DIR / "faers_ascii"
DM_DIR = CACHE_DIR / "dailymed"
for d in (CACHE_DIR, FAERS_DIR, DM_DIR):
    d.mkdir(parents=True, exist_ok=True)

QUARTERS = ["2025q3", "2025q4", "2026q1", "2026q2", "2026q3"]

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "SGLT2-SGLT1-Cardiorenal-FAERS/1.0 (academic reproducibility)"})


# ---------------------------------------------------------------------------
# OpenFDA Error-Handling Helper (strict NOT_FOUND -> 0 vs RuntimeError)
# ---------------------------------------------------------------------------
def parse_openfda_response(status_code: int, payload: dict[str, Any] | None, url: str = "") -> int:
    """Strictly differentiate OpenFDA NOT_FOUND ('No matches found' -> 0) from real API
    failures (ENDPOINT_NOT_FOUND, OVER_RATE_LIMIT, missing meta.results.total -> RuntimeError).
    """
    if status_code == 404:
        err = (payload or {}).get("error") or {}
        code = str(err.get("code", "")).upper()
        msg = str(err.get("message", "")).lower()
        if code == "NOT_FOUND" and "no matches found" in msg:
            return 0
        raise RuntimeError(f"OpenFDA 404 error (code={code}, msg={msg}) at {url}")
    if status_code != 200:
        err = (payload or {}).get("error") or {}
        raise RuntimeError(f"OpenFDA HTTP {status_code} ({err.get('code', 'UNKNOWN')}) at {url}")
    if not isinstance(payload, dict) or "meta" not in payload or "results" not in payload["meta"] or "total" not in payload["meta"]["results"]:
        raise RuntimeError(f"OpenFDA malformed payload missing meta.results.total at {url}")
    return int(payload["meta"]["results"]["total"])


# ---------------------------------------------------------------------------
# 1. Official FDA Drugs@FDA + 2026 Innovator DailyMed SPL XML Audit
# ---------------------------------------------------------------------------
DAILYMED_SPLS: list[dict[str, str]] = [
    {
        "brand": "INPEFA", "generic": "Sotagliflozin", "app_num": "NDA216203", "appl_no": "216203",
        "setid": "1a46614e-05f6-421a-b6f4-d6f8760d643a",
        "drug_class": "Dual SGLT1/SGLT2 Inhibitor (~20:1 SGLT2:SGLT1; HF & T2DM+CKD+CVRF)",
    },
    {
        "brand": "JARDIANCE", "generic": "Empagliflozin", "app_num": "NDA204629", "appl_no": "204629",
        "setid": "faf3dd6a-9cd0-39c2-0d2e-232cb3f67565",
        "drug_class": "Selective SGLT2 Inhibitor (~2,500:1 SGLT2:SGLT1; HF, CKD, T2DM)",
    },
    {
        "brand": "FARXIGA", "generic": "Dapagliflozin", "app_num": "NDA202293", "appl_no": "202293",
        "setid": "72ad22ae-efe6-4cd6-a302-98aaee423d69",
        "drug_class": "Selective SGLT2 Inhibitor (~1,200:1 SGLT2:SGLT1; HF, CKD, T2DM)",
    },
    {
        "brand": "INVOKANA", "generic": "Canagliflozin", "app_num": "NDA204042", "appl_no": "204042",
        "setid": "b9057d3b-b104-4f09-8a61-c61ef9d4a3f3",
        "drug_class": "Moderately Selective SGLT2 Inhibitor (~250:1 SGLT2:SGLT1; T2DM, DKD, CV)",
    },
]

HL7_NS = {"hl7": "urn:hl7-org:v3"}


def fetch_drugsatfda_bulk() -> dict[str, dict[str, str]]:
    zp = DM_DIR / "drugsatfda.zip"
    if not zp.exists() or zp.stat().st_size < 100_000:
        r = requests.get("https://www.fda.gov/media/89850/download", headers={"User-Agent": "Mozilla/5.0"}, timeout=60)
        r.raise_for_status()
        zp.write_bytes(r.content)

    apps = {d["appl_no"] for d in DAILYMED_SPLS}
    info: dict[str, dict[str, str]] = {a: {"orig_ap": "", "latest_ap": "", "latest_sub": "", "sponsor": ""} for a in apps}
    with zipfile.ZipFile(zp) as zf:
        with zf.open("Applications.txt") as f:
            hdr = f.readline().decode("latin1").strip().split("\t")
            i_app = hdr.index("ApplNo")
            i_sp = hdr.index("SponsorName")
            for ln in f:
                p = ln.decode("latin1", errors="ignore").strip().split("\t")
                if len(p) > max(i_app, i_sp) and p[i_app] in apps:
                    info[p[i_app]]["sponsor"] = p[i_sp].strip()
        with zf.open("Submissions.txt") as f:
            hdr = f.readline().decode("latin1").strip().split("\t")
            i_app = hdr.index("ApplNo")
            i_type = hdr.index("SubmissionType")
            i_no = hdr.index("SubmissionNo")
            i_st = hdr.index("SubmissionStatus")
            i_dt = hdr.index("SubmissionStatusDate")
            for ln in f:
                p = ln.decode("latin1", errors="ignore").strip().split("\t")
                if len(p) > i_dt and p[i_app] in apps and p[i_st].strip() == "AP":
                    dt_s = p[i_dt].strip()[:10]
                    if not dt_s:
                        continue
                    sub_id = f"{p[i_type].strip()}-{p[i_no].strip()}"
                    if p[i_type].strip() == "ORIG":
                        if not info[p[i_app]]["orig_ap"] or dt_s < info[p[i_app]]["orig_ap"]:
                            info[p[i_app]]["orig_ap"] = dt_s
                    if dt_s > info[p[i_app]]["latest_ap"]:
                        info[p[i_app]]["latest_ap"] = dt_s
                        info[p[i_app]]["latest_sub"] = sub_id
    return info


def affirmative_spl_statement(section: str, pattern: str) -> bool:
    """Require an affirmative clinical interaction/warning statement in a sentence
    not negated by 'no dosing adjustments required', 'did not alter', etc.
    """
    negated = re.compile(
        r"\b(?:no dosing adjustments? required|no dose adjustment|did not alter|does not affect|"
        r"should not alter|no (?:clinically meaningful )?(?:effect|interaction)|"
        r"not (?:a |an )?(?:strong )?(?:inhibitor|inducer)|unchanged pharmacokinetics)\b",
        re.I,
    )
    return any(
        re.search(pattern, sentence, re.I) and not negated.search(sentence)
        for sentence in re.split(r"(?<=[.!?])\s+", section)
    )


def audit_fda_labels() -> pd.DataFrame:
    dfda = fetch_drugsatfda_bulk()
    rows = []
    for rec in DAILYMED_SPLS:
        xml_p = DM_DIR / f"{rec['brand']}_{rec['setid']}.xml"
        if not xml_p.exists():
            r = SESSION.get(f"https://dailymed.nlm.nih.gov/dailymed/services/v2/spls/{rec['setid']}.xml", timeout=40)
            r.raise_for_status()
            xml_p.write_text(r.text, encoding="utf-8")
            time.sleep(0.15)
        raw = xml_p.read_text(encoding="utf-8")
        root = ET.fromstring(raw)
        eff_el = root.find("./hl7:effectiveTime", HL7_NS)
        eff_dt = eff_el.attrib.get("value", "") if eff_el is not None else ""
        if len(eff_dt) == 8:
            eff_dt = f"{eff_dt[:4]}-{eff_dt[4:6]}-{eff_dt[6:8]}"

        # Collect PLR and legacy pre-PLR section codes
        secs: dict[str, str] = {}
        for sec in root.findall(".//hl7:section", HL7_NS):
            c = sec.find("./hl7:code", HL7_NS)
            cv = c.attrib.get("code", "") if c is not None else ""
            if cv in ("34066-1", "34067-9", "43685-7", "34071-1", "42232-9", "34073-7", "34084-4", "34090-1", "43683-2"):
                secs[cv] = (secs.get(cv, "") + " " + " ".join("".join(sec.itertext()).split())).strip()

        boxed_txt = secs.get("34066-1", "")
        warn_txt = " ".join(secs.get(k, "") for k in ("43685-7", "34071-1", "42232-9")).strip()
        ddi_txt = secs.get("34073-7", "")
        ar_txt = secs.get("34084-4", "")
        rmc_txt = secs.get("43683-2", "")

        hist_p = DM_DIR / f"{rec['brand']}_history.json"
        if not hist_p.exists():
            resp = SESSION.get(f"https://dailymed.nlm.nih.gov/dailymed/services/v2/spls/{rec['setid']}/history.json", timeout=40)
            resp.raise_for_status()
            hist_p.write_text(json.dumps(resp.json()), encoding="utf-8")
        ver = root.find("./hl7:versionNumber", HL7_NS).get("value")
        hrow = next(r for r in json.loads(hist_p.read_text())["data"]["history"] if str(r["spl_version"]) == str(ver))
        pub_dt = dt.datetime.strptime(hrow["published_date"], "%b %d, %Y").date().isoformat()
        finfo = dfda.get(rec["appl_no"], {})

        # Direct section titles prevent the parent clinical pharmacology section from matching all tables.
        sections = {}
        for sec in root.findall(".//hl7:section", HL7_NS):
            title = sec.find("./hl7:title", HL7_NS)
            if title is not None:
                heading = " ".join("".join(title.itertext()).split())
                sections[heading] = " ".join(" ".join(sec.itertext()).split())
        pk = " ".join(body for heading, body in sections.items() if heading.startswith("12.3"))
        renal = " ".join(body for heading, body in sections.items() if heading.startswith("8.6"))
        rows.append({
            "brand": rec["brand"],
            "generic": rec["generic"],
            "application_number": rec["app_num"],
            "sponsor": finfo.get("sponsor", ""),
            "orig_approval_date": finfo.get("orig_ap", ""),
            "latest_fda_supplement": f"{finfo.get('latest_sub', '')} ({finfo.get('latest_ap', '')})".strip(),
            "dailymed_setid": rec["setid"],
            "spl_version": ver,
            "spl_effective_date": eff_dt,
            "dailymed_published_date": pub_dt,
            "drug_class": rec["drug_class"],
            "has_boxed_warning": bool(boxed_txt),
            "warn_dka": affirmative_spl_statement(warn_txt, r"\bketoacidosis\b"),
            "warn_volume_depletion": affirmative_spl_statement(warn_txt, r"\bvolume depletion\b"),
            "warn_urosepsis_pyelo": affirmative_spl_statement(warn_txt, r"\b(?:urosepsis|pyelonephritis)\b"),
            "warn_fournier_gangrene": affirmative_spl_statement(warn_txt, r"\b(?:fournier|necrotizing fasciitis of the perineum)\b"),
            "warn_lower_limb_amputation": affirmative_spl_statement(warn_txt, r"\blower limb amputation"),
            "warn_bone_fracture": affirmative_spl_statement(warn_txt, r"\bbone fracture\b"),
            "ar_diarrhea_sglt1_table": affirmative_spl_statement(ar_txt, r"\bdiarrhea\b"),
            "ddi_digoxin": affirmative_spl_statement(ddi_txt, r"\bdigoxin\b"),
            "ddi_ugt_inducers": affirmative_spl_statement(ddi_txt, r"\b(?:ugt|uridine 5'-diphospho-glucuronosyltransferase|rifampin|rifampicin)\b"),
            "ddi_lithium": affirmative_spl_statement(ddi_txt, r"\blithium\b"),
            "pk_12p3_tables_5_6_no_dose_adjustment_digoxin_rifampin": all(re.search(term, pk, re.I) for term in
                ("Table 5", "Table 6", "No dosing adjustments required", "digoxin", "rifampin")),
            "renal_8p6_fracture_observation": bool(re.search(r"fracture", renal, re.I)),
            "recent_major_changes": rmc_txt[:220],
        })

    df = pd.DataFrame(rows)
    # Programmatic assertions verifying live-inspected innovator label matrix
    idx = df.set_index("brand")
    for b in ("INPEFA", "JARDIANCE", "FARXIGA", "INVOKANA"):
        assert bool(idx.loc[b, "warn_dka"]) is True
        assert bool(idx.loc[b, "warn_volume_depletion"]) is True
        assert bool(idx.loc[b, "warn_urosepsis_pyelo"]) is True
        assert bool(idx.loc[b, "warn_fournier_gangrene"]) is True
        assert bool(idx.loc[b, "ddi_lithium"]) is True
        assert bool(idx.loc[b, "has_boxed_warning"]) is False
    assert bool(idx.loc["INVOKANA", "warn_lower_limb_amputation"]) is True
    assert bool(idx.loc["JARDIANCE", "warn_lower_limb_amputation"]) is True
    assert bool(idx.loc["FARXIGA", "warn_lower_limb_amputation"]) is False
    assert bool(idx.loc["INPEFA", "warn_lower_limb_amputation"]) is False
    assert bool(idx.loc["INVOKANA", "warn_bone_fracture"]) is True
    assert bool(idx.loc["INPEFA", "warn_bone_fracture"]) is False
    assert bool(idx.loc["INPEFA", "ar_diarrhea_sglt1_table"]) is True
    assert bool(idx.loc["INPEFA", "ddi_digoxin"]) is True and bool(idx.loc["INVOKANA", "ddi_digoxin"]) is True
    assert bool(idx.loc["FARXIGA", "ddi_digoxin"]) is False and bool(idx.loc["JARDIANCE", "ddi_digoxin"]) is False
    assert bool(idx.loc["INPEFA", "ddi_ugt_inducers"]) is True and bool(idx.loc["INVOKANA", "ddi_ugt_inducers"]) is True
    assert bool(idx.loc["FARXIGA", "ddi_ugt_inducers"]) is False and bool(idx.loc["JARDIANCE", "ddi_ugt_inducers"]) is False

    df.to_csv(BASE_DIR / "fda_sglt_label_comparison.csv", index=False)
    print(f"[PASS] Audited {len(df)} 2026 Innovator DailyMed SPLs against official Drugs@FDA")
    return df


# ---------------------------------------------------------------------------
# 2. ISO-2 Country Classification, Single-Agent Isolation, Endpoints & Strata
# ---------------------------------------------------------------------------
ISO_3166_1_ALPHA2 = {
    "AD","AE","AF","AG","AI","AL","AM","AO","AQ","AR","AS","AT","AU","AW","AX","AZ",
    "BA","BB","BD","BE","BF","BG","BH","BI","BJ","BL","BM","BN","BO","BQ","BR","BS","BT","BV","BW","BY","BZ",
    "CA","CC","CD","CF","CG","CH","CI","CK","CL","CM","CN","CO","CR","CU","CV","CW","CX","CY","CZ",
    "DE","DJ","DK","DM","DO","DZ","EC","EE","EG","EH","ER","ES","ET","FI","FJ","FK","FM","FO","FR",
    "GA","GB","GD","GE","GF","GG","GH","GI","GL","GM","GN","GP","GQ","GR","GS","GT","GU","GW","GY",
    "HK","HM","HN","HR","HT","HU","ID","IE","IL","IM","IN","IO","IQ","IR","IS","IT",
    "JE","JM","JO","JP","KE","KG","KH","KI","KM","KN","KP","KR","KW","KY","KZ",
    "LA","LB","LC","LI","LK","LR","LS","LT","LU","LV","LY","MA","MC","MD","ME","MF","MG","MH","MK","ML","MM","MN","MO","MP","MQ","MR","MS","MT","MU","MV","MW","MX","MY","MZ",
    "NA","NC","NE","NF","NG","NI","NL","NO","NP","NR","NU","NZ","OM",
    "PA","PE","PF","PG","PH","PK","PL","PM","PN","PR","PS","PT","PW","PY","QA",
    "RE","RO","RS","RU","RW","SA","SB","SC","SD","SE","SG","SH","SI","SJ","SK","SL","SM","SN","SO","SR","SS","ST","SV","SX","SY","SZ",
    "TC","TD","TF","TG","TH","TJ","TK","TL","TM","TN","TO","TR","TT","TV","TW","TZ",
    "UA","UG","UM","US","UY","UZ","VA","VC","VE","VG","VI","VN","VU","WF","WS","YE","YT","ZA","ZM","ZW",
}


def classify_iso2_country(code: str) -> str:
    c = (code or "").strip().upper()
    if not c or c in ("COUNTRY NOT SPECIFIED", "UNK", "UNKNOWN"):
        return "Missing"
    if c == "US":
        return "US"
    if c == "EU":
        return "Supranational_EU"
    if c in ISO_3166_1_ALPHA2:
        return "Known_NonUS"
    return "Unassigned_Code"


# Whole-token single-agent gliflozin isolation (strictly excludes all fixed-dose combinations!)
FDC_EXCLUDE_RE = re.compile(
    r"\b(?:SYNJARDY|XIGDUO|INVOKAMET|GLYXAMBI|QTERN|QTERNMET|TRIJARDY|SEGLUROMET|STEGLUJAN|"
    r"VOKANAMET|EDISTRIDE\s+MET|EBZOL|METFORMIN|LINAGLIPTIN|SAXAGLIPTIN|SITAGLIPTIN|"
    r"ERTUGLIFLOZIN|BEXAGLIFLOZIN|BRENZAVVY|STEGLATRO|IPRAGLIFLOZIN|LUFEGLIFLOZIN|TOFO?GLIFLOZIN)\b",
    re.I,
)

ARM_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("Sotagliflozin", re.compile(r"\b(?:SOTAGLIFLOZIN|INPEFA|ZYNQUISTA)\b", re.I)),
    ("Canagliflozin", re.compile(r"\b(?:CANAGLIFLOZIN|INVOKANA)\b", re.I)),
    ("Empagliflozin", re.compile(r"\b(?:EMPAGLIFLOZIN|JARDIANCE)\b", re.I)),
    ("Dapagliflozin", re.compile(r"\b(?:DAPAGLIFLOZIN|FARXIGA|FORXIGA)\b", re.I)),
]


def match_single_agent_arm(drugname: str, prod_ai: str, route: str = "") -> str | None:
    dn = (drugname or "").strip().upper()
    pa = (prod_ai or "").strip().upper()
    comb = f"{dn} {pa}"
    # Strictly exclude fixed-dose combinations (multi-ingredient delimiters or named FDC brands/co-actives)
    if any(sep in dn for sep in ("/", "+", "\\")) or any(sep in pa for sep in ("/", "+", "\\")):
        return None
    if FDC_EXCLUDE_RE.search(comb):
        return None
    matched = [arm for arm, pat in ARM_PATTERNS if pat.search(comb)]
    if len(matched) == 1:
        return matched[0]
    return None


# Indication regexes (strictly clean mutually informative disease strata)
HF_INDI_RE = re.compile(
    r"\b(?:CARDIAC FAILURE|HEART FAILURE|CARDIOMYOPATHY|LEFT VENTRICULAR (?:DYSFUNCTION|FAILURE)|"
    r"SYSTOLIC DYSFUNCTION|DIASTOLIC DYSFUNCTION|VENTRICULAR DYSFUNCTION|CHRONIC HEART FAILURE|"
    r"CONGESTIVE CARDIAC FAILURE)\b",
    re.I,
)
CKD_INDI_RE = re.compile(
    r"\b(?:CHRONIC KIDNEY DISEASE|DIABETIC NEPHROPATHY|DIABETIC KIDNEY DISEASE|RENAL FAILURE CHRONIC|"
    r"CHRONIC RENAL FAILURE|RENAL IMPAIRMENT|PROTEINURIA|ALBUMINURIA|NEPHROPATHY|GLOMERULONEPHRITIS|"
    r"END STAGE RENAL DISEASE|STAGE [1-5] CHRONIC KIDNEY)\b",
    re.I,
)
T2DM_INDI_RE = re.compile(
    r"\b(?:TYPE 2 DIABETES MELLITUS|DIABETES MELLITUS NON-INSULIN-DEPENDENT|NON-INSULIN-DEPENDENT DIABETES)\b",
    re.I,
)
STRICT_HF_RE = re.compile(r"\b(?:CARDIAC|HEART|VENTRICULAR) FAILURE\b", re.I)
STRICT_CKD_RE = re.compile(
    r"\b(?:CHRONIC KIDNEY DISEASE|DIABETIC NEPHROPATHY|DIABETIC KIDNEY DISEASE|RENAL FAILURE CHRONIC|"
    r"CHRONIC RENAL FAILURE|RENAL TRANSPLANT|KIDNEY TRANSPLANT|IGA NEPHROPATHY|GLOMERULONEPHRITIS|END STAGE RENAL DISEASE|STAGE [1-5] CHRONIC KIDNEY)\b", re.I,
)
T1DM_EXCL_RE = re.compile(r"\b(?:TYPE 1 DIABETES|(?<!NON-)(?<!NON )INSULIN-DEPENDENT DIABETES)\b", re.I)

# Within-arm co-medication regexes (4 pharmacological classes + 3 true non-interacting negative controls)
COMED_PATTERNS: dict[str, re.Pattern[str]] = {
    "Loop_Diuretic": re.compile(r"\b(?:FUROSEMIDE|LASIX|BUMETANIDE|BUMEX|TORSEMIDE|TORASEMIDE|DEMADEX|ETHACRYNIC)\b", re.I),
    "Insulin": re.compile(r"\b(?:INSULIN|GLARGINE|LANTUS|TOUJEO|BASAGLAR|DETEMIR|LEVEMIR|DEGLUDEC|TRESIBA|LISPRO|HUMALOG|ASPART|NOVOLOG|FIASP|GLULISINE|APIDRA|HUMULIN|NOVOLIN)\b", re.I),
    "RAASi": re.compile(r"\b(?:LISINOPRIL|RAMIPRIL|ENALAPRIL|PERINDOPRIL|CAPTOPRIL|BENAZEPRIL|QUINAPRIL|FOSINOPRIL|TRANDOLAPRIL|LOSARTAN|VALSARTAN|IRBESARTAN|CANDESARTAN|OLMESARTAN|TELMISARTAN|AZILSARTAN|SACUBITRIL|ENTRESTO)\b", re.I),
    "GLP1RA": re.compile(r"\b(?:SEMAGLUTIDE|OZEMPIC|WEGOVY|RYBELSUS|TIRZEPATIDE|MOUNJARO|ZEPBOUND|DULAGLUTIDE|TRULICITY|LIRAGLUTIDE|VICTOZA|SAXENDA|EXENATIDE|BYDUREON|BYETTA|LIXISENATIDE)\b", re.I),
    "NegCtrl_Levothyroxine": re.compile(r"\b(?:LEVOTHYROXINE|SYNTHROID|EUTHYROX|LEVOXYL|TIROSINT)\b", re.I),
    "NegCtrl_Atorvastatin": re.compile(r"\b(?:ATORVASTATIN|LIPITOR)\b", re.I),
    "NegCtrl_Pantoprazole": re.compile(r"\b(?:PANTOPRAZOLE|PROTONIX)\b", re.I),
}

# 15 Explicit (Pure PT) and [Composite] Endpoints
ENDPOINTS: dict[str, set[str]] = {
    "Diarrhoea (Pure PT)": {"DIARRHOEA"},
    "Diarrhoea / Osmotic GI [Composite]": {
        "DIARRHOEA", "FREQUENT BOWEL MOVEMENTS", "GASTROINTESTINAL HYPERMOTILITY",
        "FAECES WATERY", "ABDOMINAL PAIN", "ABDOMINAL PAIN LOWER", "ABDOMINAL PAIN UPPER", "FLATULENCE",
    },
    "Diabetic Ketoacidosis / Euglycaemic DKA [Composite]": {
        "DIABETIC KETOACIDOSIS", "EUGLYCAEMIC DIABETIC KETOACIDOSIS", "KETOACIDOSIS",
        "DIABETIC METABOLIC ACIDOSIS", "KETOACIDOTIC COMA",
    },
    "Euglycaemic DKA (Pure PT)": {"EUGLYCAEMIC DIABETIC KETOACIDOSIS"},
    "Ketoacidosis (Pure PT)": {"KETOACIDOSIS"},
    "Fournier's Gangrene (Pure PT)": {"FOURNIER'S GANGRENE"},
    "Genital Mycotic Infection [Composite]": {
        "VULVOVAGINAL MYCOTIC INFECTION", "VULVOVAGINAL CANDIDIASIS", "BALANOPOSTHITIS",
        "BALANITIS CANDIDA", "GENITAL CANDIDIASIS", "GENITAL INFECTION FUNGAL",
        "FUNGAL BALANITIS", "GENITAL INFECTION", "VULVOVAGINAL PRURITUS", "CANDIDA INFECTION",
    },
    "Urinary Tract Infection / Urosepsis [Composite]": {
        "URINARY TRACT INFECTION", "UROSEPSIS", "PYELONEPHRITIS", "PYELONEPHRITIS ACUTE",
        "CYSTITIS", "ESCHERICHIA URINARY TRACT INFECTION", "URINARY TRACT INFECTION BACTERIAL",
        "KIDNEY INFECTION",
    },
    "Volume Depletion / Orthostatic Hypotension [Composite]": {
        "DEHYDRATION", "HYPOVOLAEMIA", "HYPOTENSION", "ORTHOSTATIC HYPOTENSION",
        "SYNCOPE", "PRESYNCOPE", "BLOOD PRESSURE DECREASED", "HYPOVOLAEMIC SHOCK",
    },
    "Acute Kidney Injury [Composite]": {
        "ACUTE KIDNEY INJURY", "RENAL FAILURE", "RENAL IMPAIRMENT",
        "GLOMERULAR FILTRATION RATE DECREASED", "BLOOD CREATININE INCREASED",
        "AZOTAEMIA", "OLIGURIA", "ANURIA", "PRERENAL FAILURE",
    },
    "Lower Limb Amputation [Composite]": {
        "TOE AMPUTATION", "FOOT AMPUTATION", "LEG AMPUTATION", "LIMB AMPUTATION",
        "BELOW KNEE AMPUTATION", "ABOVE KNEE AMPUTATION", "AMPUTATION",
        "METATARSAL AMPUTATION", "FOREFOOT AMPUTATION",
    },
    "Bone Fracture [Composite]": {
        "FRACTURE", "HIP FRACTURE", "FEMUR FRACTURE", "SPINAL FRACTURE",
        "FOOT FRACTURE", "ANKLE FRACTURE", "WRIST FRACTURE", "RADIUS FRACTURE",
        "HUMERUS FRACTURE", "RIB FRACTURE", "LOWER LIMB FRACTURE", "UPPER LIMB FRACTURE",
        "OSTEOPOROTIC FRACTURE", "PATHOLOGICAL FRACTURE", "COMPRESSION FRACTURE",
    },
    "Hypoglycaemia [Composite]": {
        "HYPOGLYCAEMIA", "BLOOD GLUCOSE DECREASED", "HYPOGLYCAEMIC COMA",
        "HYPOGLYCAEMIC SEIZURE", "HYPOGLYCAEMIC UNCONSCIOUSNESS", "SHOCK HYPOGLYCAEMIC",
    },
    "Ischaemic Stroke / TIA [Composite]": {
        "ISCHAEMIC STROKE", "CEREBROVASCULAR ACCIDENT", "CEREBRAL INFARCTION",
        "TRANSIENT ISCHAEMIC ATTACK", "EMBOLIC STROKE", "THROMBOTIC STROKE",
        "LACUNAR STROKE", "CEREBRAL ISCHAEMIA",
    },
    "Fatal Outcome (OUTC=DE)": set(),  # Strictly from OUTC table OUTC_COD == 'DE'
}


def parse_faers_date(s: str) -> dt.date | None:
    s = (s or "").strip()
    if len(s) == 8 and s.isdigit():
        try:
            return dt.date(int(s[:4]), int(s[4:6]), int(s[6:8]))
        except ValueError:
            return None
    return None


def parse_age_years(val: str, unit: str) -> float:
    try:
        v = float(val)
    except (TypeError, ValueError):
        return float("nan")
    u = (unit or "").strip().upper()
    if u in ("YR", ""):
        yrs = v
    elif u == "DEC":
        yrs = v * 10.0
    elif u == "MON":
        yrs = v / 12.0
    elif u == "WK":
        yrs = v / 52.1775
    elif u == "DY":
        yrs = v / 365.25
    elif u == "HR":
        yrs = v / 8766.0
    else:
        return float("nan")
    return yrs if 0.0 <= yrs <= 115.0 else float("nan")


def ensure_faers_zips() -> list[Path]:
    zips = []
    for q in QUARTERS:
        zp = FAERS_DIR / f"faers_ascii_{q}.zip"
        if not zp.exists() or zp.stat().st_size < 1_000_000:
            url = f"https://fis.fda.gov/content/Exports/faers_ascii_{q}.zip"
            print(f"Downloading official FDA FAERS archive: {url}")
            r = SESSION.get(url, timeout=180)
            r.raise_for_status()
            zp.write_bytes(r.content)
        zips.append(zp)
    return zips


def find_member(zf: zipfile.ZipFile, prefix: str) -> str | None:
    pat = re.compile(rf"(^|/)(?:ASCII/|Deleted/)?{prefix}\d+Q\d+\.txt$", re.I)
    for nm in zf.namelist():
        if pat.search(nm):
            return nm
    return None


def load_faers_archives(zip_paths: list[Path]) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Streaming two-pass official FAERS ASCII reader with 3-tier DELETE accounting,
    latest-(CASEVERSION, PRIMARYID) deduplication, strict PS DRUG_SEQ linkage for
    INDI and THER, and self-co-medication exclusion.
    """
    delete_caseids: set[str] = set()
    for zp in zip_paths:
        with zipfile.ZipFile(zp) as zf:
            dmem = find_member(zf, "DELETE")
            if dmem:
                with zf.open(dmem) as f:
                    for raw in f:
                        cid = raw.decode("latin1", errors="ignore").strip().split("$")[0].strip()
                        if cid and cid.isdigit():
                            delete_caseids.add(cid)

    # Pass 1: DEMO deduplication & 3-tier DELETE accounting
    raw_demo_rows = 0
    matched_delete_caseids: set[str] = set()
    removed_demo_rows = 0
    best_by_caseid: dict[str, tuple[int, int, str, dict[str, Any]]] = {}

    for zp in zip_paths:
        q_label = re.search(r"(20\d\dq\d)", zp.name, re.I)
        q_str = q_label.group(1).upper() if q_label else zp.stem
        with zipfile.ZipFile(zp) as zf:
            mem = find_member(zf, "DEMO")
            if not mem:
                raise RuntimeError(f"Missing DEMO table in {zp}")
            with zf.open(mem) as f:
                hdr = [h.strip().lower() for h in f.readline().decode("latin1").strip().split("$")]
                idx_pid = hdr.index("primaryid")
                idx_cid = hdr.index("caseid")
                idx_ver = hdr.index("caseversion")
                idx_age = hdr.index("age")
                idx_agec = hdr.index("age_cod")
                idx_sex = hdr.index("sex")
                idx_occp = hdr.index("occp_cod")
                idx_rc = hdr.index("reporter_country")
                idx_init = hdr.index("init_fda_dt")
                idx_evt = hdr.index("event_dt")
                idx_sender = hdr.index("mfr_sndr")
                idx_type = hdr.index("rept_cod")
                idx_mfr_num = hdr.index("mfr_num")
                idx_date = hdr.index("fda_dt")
                for raw in f:
                    p = raw.decode("latin1", errors="ignore").rstrip("\r\n").split("$")
                    if len(p) <= max(idx_pid, idx_cid, idx_ver, idx_rc):
                        continue
                    raw_demo_rows += 1
                    cid = p[idx_cid].strip()
                    if cid in delete_caseids:
                        matched_delete_caseids.add(cid)
                        removed_demo_rows += 1
                        continue
                    pid = p[idx_pid].strip()
                    try:
                        ver_i = int(p[idx_ver].strip() or 0)
                        pid_i = int(pid)
                    except ValueError:
                        continue
                    prev = best_by_caseid.get(cid)
                    if prev is None or (ver_i, pid_i) > (prev[0], prev[1]):
                        age_y = parse_age_years(p[idx_age], p[idx_agec]) if idx_agec < len(p) else float("nan")
                        sex_v = p[idx_sex].strip().upper() if idx_sex < len(p) else ""
                        if sex_v not in ("M", "F"):
                            sex_v = "UNK"
                        occp_v = p[idx_occp].strip().upper() if idx_occp < len(p) else ""
                        rc_v = classify_iso2_country(p[idx_rc] if idx_rc < len(p) else "")
                        best_by_caseid[cid] = (
                            ver_i,
                            pid_i,
                            pid,
                            {
                                "primaryid": pid,
                                "caseid": cid,
                                "quarter": q_str,
                                "caseversion": ver_i,
                                "mfr_sndr": p[idx_sender].strip().upper(),
                                "az_case_number": "ASTRAZENECA" in p[idx_mfr_num].upper(),
                                "rept_cod": p[idx_type].strip().upper(),
                                "fda_dt": p[idx_date].strip(),
                                "occupation": occp_v,
                                "age": age_y,
                                "sex": sex_v,
                                "is_hcp": occp_v in ("MD", "PH", "OT", "HP"),
                                "country_cat": rc_v,
                                "init_fda_dt": p[idx_init].strip() if idx_init < len(p) else "",
                                "event_dt": p[idx_evt].strip() if idx_evt < len(p) else "",
                                "ps_arms": set(),
                                "ps_seqs": set(),
                                "all_drug_rows": [],
                                "arm": None,
                                "comeds": set(),
                                "ps_indis": set(),
                                "pts": set(),
                                "fatal": False,
                                "ther_dur_stop": [],
                                "ther_dur_init": [],
                            },
                        )

    cases: dict[str, dict[str, Any]] = {rec[2]: rec[3] for rec in best_by_caseid.values()}
    audit_meta = {
        "raw_demo_rows": raw_demo_rows,
        "delete_tier1_unique_ids": len(delete_caseids),
        "delete_tier2_matched_demo_caseids": len(matched_delete_caseids),
        "delete_tier3_removed_demo_rows": removed_demo_rows,
        "dedup_unique_cases": len(cases),
    }

    # Pass 2: DRUG, REAC, OUTC, INDI, THER (strictly on kept latest PRIMARYIDs)
    arm_cases_pids: set[str] = set()
    for zp in zip_paths:
        with zipfile.ZipFile(zp) as zf:
            dmem = find_member(zf, "DRUG")
            if dmem:
                with zf.open(dmem) as f:
                    hdr = [h.strip().lower() for h in f.readline().decode("latin1").strip().split("$")]
                    i_pid = hdr.index("primaryid")
                    i_seq = hdr.index("drug_seq")
                    i_role = hdr.index("role_cod")
                    i_dn = hdr.index("drugname")
                    i_pa = hdr.index("prod_ai")
                    i_rt = hdr.index("route") if "route" in hdr else -1
                    for raw in f:
                        p = raw.decode("latin1", errors="ignore").rstrip("\r\n").split("$")
                        if len(p) <= max(i_pid, i_seq, i_role, i_dn, i_pa):
                            continue
                        pid = p[i_pid].strip()
                        c = cases.get(pid)
                        if c is None:
                            continue
                        role = p[i_role].strip().upper()
                        seq = p[i_seq].strip()
                        dn = p[i_dn].strip()
                        pa = p[i_pa].strip()
                        rt = p[i_rt].strip() if 0 <= i_rt < len(p) else ""
                        if role == "PS":
                            m_arm = match_single_agent_arm(dn, pa, rt)
                            if m_arm is not None:
                                c["ps_arms"].add(m_arm)
                                c["ps_seqs"].add(seq)
                            else:
                                c["ps_arms"].add("__OTHER_PS__")
                        c["all_drug_rows"].append((seq, role, f"{dn} {pa}".upper()))

    # Finalize mutually exclusive single-agent PS arm & strictly non-self co-medications
    arm_pat_map = dict(ARM_PATTERNS)
    for pid, c in cases.items():
        if len(c["ps_arms"]) == 1:
            only_arm = next(iter(c["ps_arms"]))
            if only_arm != "__OTHER_PS__":
                c["arm"] = only_arm
                arm_cases_pids.add(pid)
                self_pat = arm_pat_map[only_arm]
                for seq, role, txt in c["all_drug_rows"]:
                    if seq in c["ps_seqs"] and role == "PS":
                        continue
                    if self_pat.search(txt):
                        continue
                    for cm_name, cm_pat in COMED_PATTERNS.items():
                        if cm_pat.search(txt):
                            c["comeds"].add(cm_name)
        c["all_drug_rows"] = []

    all_target_pts = {"DEATH"}.union(*ENDPOINTS.values())
    for zp in zip_paths:
        with zipfile.ZipFile(zp) as zf:
            rmem = find_member(zf, "REAC")
            if rmem:
                with zf.open(rmem) as f:
                    hdr = [h.strip().lower() for h in f.readline().decode("latin1").strip().split("$")]
                    i_pid = hdr.index("primaryid")
                    i_pt = hdr.index("pt")
                    for raw in f:
                        p = raw.decode("latin1", errors="ignore").rstrip("\r\n").split("$")
                        if len(p) <= max(i_pid, i_pt):
                            continue
                        c = cases.get(p[i_pid].strip())
                        if c is None:
                            continue
                        pt = p[i_pt].strip().upper()
                        if pt in all_target_pts:
                            c["pts"].add(pt)

            omem = find_member(zf, "OUTC")
            if omem:
                with zf.open(omem) as f:
                    hdr = [h.strip().lower() for h in f.readline().decode("latin1").strip().split("$")]
                    i_pid = hdr.index("primaryid")
                    i_oc = hdr.index("outc_cod")
                    for raw in f:
                        p = raw.decode("latin1", errors="ignore").rstrip("\r\n").split("$")
                        if len(p) <= max(i_pid, i_oc):
                            continue
                        if p[i_oc].strip().upper() == "DE":
                            c = cases.get(p[i_pid].strip())
                            if c is not None:
                                c["fatal"] = True

            imem = find_member(zf, "INDI")
            if imem:
                with zf.open(imem) as f:
                    hdr = [h.strip().lower() for h in f.readline().decode("latin1").strip().split("$")]
                    i_pid = hdr.index("primaryid")
                    i_dseq = hdr.index("indi_drug_seq")
                    i_pt = hdr.index("indi_pt")
                    for raw in f:
                        p = raw.decode("latin1", errors="ignore").rstrip("\r\n").split("$")
                        if len(p) <= max(i_pid, i_dseq, i_pt):
                            continue
                        pid = p[i_pid].strip()
                        if pid not in arm_cases_pids:
                            continue
                        c = cases[pid]
                        if p[i_dseq].strip() in c["ps_seqs"]:
                            c["ps_indis"].add(p[i_pt].strip().upper())

            tmem = find_member(zf, "THER")
            if tmem:
                with zf.open(tmem) as f:
                    hdr = [h.strip().lower() for h in f.readline().decode("latin1").strip().split("$")]
                    i_pid = hdr.index("primaryid")
                    i_dseq = hdr.index("dsg_drug_seq")
                    i_st = hdr.index("start_dt")
                    i_en = hdr.index("end_dt")
                    for raw in f:
                        p = raw.decode("latin1", errors="ignore").rstrip("\r\n").split("$")
                        if len(p) <= max(i_pid, i_dseq, i_st, i_en):
                            continue
                        pid = p[i_pid].strip()
                        if pid not in arm_cases_pids:
                            continue
                        c = cases[pid]
                        if p[i_dseq].strip() not in c["ps_seqs"]:
                            continue
                        d_start = parse_faers_date(p[i_st])
                        if d_start is None:
                            continue
                        d_end = parse_faers_date(p[i_en])
                        if d_end is not None and d_end >= d_start:
                            dur = (d_end - d_start).days
                            if 0 <= dur <= 3650:
                                c["ther_dur_stop"].append(dur)
                        d_init = parse_faers_date(c["init_fda_dt"])
                        if d_init is not None and d_init >= d_start:
                            dur2 = (d_init - d_start).days
                            if 0 <= dur2 <= 3650:
                                c["ther_dur_init"].append(dur2)

    return cases, audit_meta


# ---------------------------------------------------------------------------
# 3. Statistical Engine (Fisher, ROR/PRR/Gamma IC025, Separation-Pruned GLM)
# ---------------------------------------------------------------------------
def compute_2x2_metrics(a: int, b: int, c: int, d: int) -> dict[str, float]:
    """Exact two-sided Fisher p-value, Haldane-corrected ROR (95% CI), PRR, and
    exact Gamma(shape=0.5, rate=0.5) Bayesian Information Component lower bound IC025.
    """
    _, p_fisher = stats.fisher_exact([[a, b], [c, d]], alternative="two-sided")
    aa, bb, cc, dd = float(a), float(b), float(c), float(d)
    if min(a, b, c, d) == 0:
        aa += 0.5; bb += 0.5; cc += 0.5; dd += 0.5
    ror = (aa * dd) / (bb * cc)
    se = math.sqrt(1.0 / aa + 1.0 / bb + 1.0 / cc + 1.0 / dd)
    ror_lo = math.exp(math.log(ror) - 1.959964 * se)
    ror_hi = math.exp(math.log(ror) + 1.959964 * se)
    prr = (aa / (aa + bb)) / (cc / (cc + dd))
    N = a + b + c + d
    expected = ((a + b) * (a + c)) / max(1.0, float(N))
    ic025 = float(np.log2(stats.gamma.ppf(0.025, a + 0.5) / (expected + 0.5)))
    return {
        "ror": ror, "ror_lo": ror_lo, "ror_hi": ror_hi,
        "prr": prr, "ic025": ic025, "p_fisher": float(p_fisher),
    }


def fit_guarded_glm(
    df: pd.DataFrame, outcome_col: str, exposure_col: str, extra_covs: list[str] | None = None
) -> dict[str, Any]:
    """Separation-pruned multivariable binomial IRLS GLM with ALL-parameter separation
    guard (max |beta| < 15.0 & max SE < 10.0 across intercept, exposure & every nuisance
    covariate), EPV reporting, and >85% missing-sex positivity/collinearity guard.
    """
    n_tot = len(df)
    y = df[outcome_col].astype(int).to_numpy()
    if n_tot < 20 or y.sum() < 3 or (n_tot - y.sum()) < 3:
        return {"converged": False, "status": "UNDERPOWERED", "adj_or": np.nan, "adj_lo": np.nan, "adj_hi": np.nan, "adj_p": np.nan, "covs_used": "", "sex_guard_triggered": False}

    miss_sex_exp = float((df.loc[df[exposure_col] == 1, "sex"] == "UNK").mean()) if (df[exposure_col] == 1).any() else 0.0
    miss_sex_ref = float((df.loc[df[exposure_col] == 0, "sex"] == "UNK").mean()) if (df[exposure_col] == 0).any() else 0.0
    sex_guard = (miss_sex_exp > 0.85) or (miss_sex_ref > 0.85)

    cov_cols: list[str] = [exposure_col]
    work = df.copy()
    work["age_ge60"] = (work["age"] >= 60.0).astype(int)
    work["age_missing"] = work["age"].isna().astype(int)
    work["sex_male"] = (work["sex"] == "M").astype(int)
    work["sex_unk"] = (work["sex"] == "UNK").astype(int)
    work["is_us"] = (work["country_cat"] == "US").astype(int)
    work["hcp_flag"] = work["is_hcp"].astype(int)

    cand_covs = ["age_ge60", "age_missing", "is_us", "hcp_flag"]
    if not sex_guard:
        cand_covs = ["age_ge60", "age_missing", "sex_male", "sex_unk", "is_us", "hcp_flag"]
    if extra_covs:
        cand_covs.extend(extra_covs)

    for c in cand_covs:
        if c not in work.columns or c in cov_cols:
            continue
        vals = work[c].to_numpy(dtype=float)
        if np.std(vals) < 1e-6:
            continue
        if work.loc[work[outcome_col] == 1, c].nunique() < 2:
            continue
        cov_cols.append(c)

    X = sm.add_constant(work[cov_cols].astype(float), has_constant="add")
    keep = ["const", exposure_col]
    for c in cov_cols[1:]:
        trial = X[keep + [c]].to_numpy()
        if np.linalg.matrix_rank(trial) > np.linalg.matrix_rank(X[keep].to_numpy()):
            keep.append(c)
    X = X[keep]

    try:
        mod = sm.GLM(y, X, family=sm.families.Binomial())
        res = mod.fit(maxiter=100, tol=1e-10)
        b = float(res.params[exposure_col])
        se = float(res.bse[exposure_col])
        p = float(res.pvalues[exposure_col])
        grad_max = float(np.max(np.abs(mod.score(res.params))))
        epv = float(min(y.sum(), len(y) - y.sum())) / max(1, len(keep) - 1)
        all_beta_ok = float(np.max(np.abs(res.params.to_numpy()))) < 15.0
        all_se_ok = float(np.max(res.bse.to_numpy())) < 10.0
        ok = bool(res.converged) and math.isfinite(b) and math.isfinite(se) and all_beta_ok and all_se_ok and grad_max < 1e-6
        if not ok:
            return {"converged": False, "status": "SEPARATION_OR_NONCONVERGED", "epv": epv, "adj_or": np.nan, "adj_lo": np.nan, "adj_hi": np.nan, "adj_p": np.nan, "covs_used": ";".join(keep[2:]), "sex_guard_triggered": sex_guard}
        return {
            "converged": True,
            "status": "CONVERGED",
            "epv": epv,
            "adj_or": math.exp(b),
            "adj_lo": math.exp(b - 1.959964 * se),
            "adj_hi": math.exp(b + 1.959964 * se),
            "adj_p": p,
            "max_abs_grad": grad_max,
            "covs_used": ";".join(keep[2:]),
            "sex_guard_triggered": sex_guard,
        }
    except Exception:
        return {"converged": False, "status": "FIT_ERROR", "adj_or": np.nan, "adj_lo": np.nan, "adj_hi": np.nan, "adj_p": np.nan, "covs_used": "", "sex_guard_triggered": sex_guard}


# ---------------------------------------------------------------------------
# 4. Embedded Production Unit-Test Suite
# ---------------------------------------------------------------------------
def run_unit_tests() -> None:
    # A. OpenFDA error-handling unit test
    assert parse_openfda_response(404, {"error": {"code": "NOT_FOUND", "message": "No matches found!"}}) == 0
    for bad_status, bad_body in [
        (404, {"error": {"code": "ENDPOINT_NOT_FOUND", "message": "Invalid endpoint"}}),
        (429, {"error": {"code": "OVER_RATE_LIMIT", "message": "Rate limit"}}),
        (200, {"meta": {"results": {}}}),
    ]:
        raised = False
        try:
            parse_openfda_response(bad_status, bad_body)
        except RuntimeError:
            raised = True
        assert raised, f"Expected RuntimeError for status={bad_status}"

    # B. ISO-2 5-category country unit test (NA = Namibia -> Known_NonUS)
    assert classify_iso2_country("US") == "US"
    assert classify_iso2_country("NA") == "Known_NonUS"
    assert classify_iso2_country("JP") == "Known_NonUS"
    assert classify_iso2_country("EU") == "Supranational_EU"
    assert classify_iso2_country("ZZ") == "Unassigned_Code"
    assert classify_iso2_country("") == "Missing"

    # C. Single-agent & FDC exclusion unit tests
    assert match_single_agent_arm("INPEFA", "SOTAGLIFLOZIN") == "Sotagliflozin"
    assert match_single_agent_arm("JARDIANCE", "EMPAGLIFLOZIN") == "Empagliflozin"
    assert match_single_agent_arm("FARXIGA", "DAPAGLIFLOZIN") == "Dapagliflozin"
    assert match_single_agent_arm("INVOKANA", "CANAGLIFLOZIN") == "Canagliflozin"
    for fdc_dn, fdc_pa in [
        ("SYNJARDY", "EMPAGLIFLOZIN\\METFORMIN HYDROCHLORIDE"),
        ("XIGDUO XR", "DAPAGLIFLOZIN\\METFORMIN"),
        ("INVOKAMET", "CANAGLIFLOZIN\\METFORMIN"),
        ("GLYXAMBI", "EMPAGLIFLOZIN\\LINAGLIPTIN"),
        ("QTERN", "DAPAGLIFLOZIN\\SAXAGLIPTIN"),
        ("TRIJARDY XR", "EMPAGLIFLOZIN\\LINAGLIPTIN\\METFORMIN"),
        ("JARDIANCE + METFORMIN", "EMPAGLIFLOZIN"),
        ("FARXIGA / METFORMIN", "DAPAGLIFLOZIN"),
    ]:
        assert match_single_agent_arm(fdc_dn, fdc_pa) is None, f"Failed FDC exclusion for {fdc_dn}"

    # D. Negation-aware SPL parsing unit test
    assert not affirmative_spl_statement("No dosing adjustments required for the following: Digoxin 0.25 mg, Rifampin 600 mg.", r"\bdigoxin\b")
    assert affirmative_spl_statement("There is an increase in the exposure of digoxin when coadministered with INPEFA 400 mg.", r"\bdigoxin\b")

    # E. Indication regex hygiene tests
    assert T2DM_INDI_RE.search("Non-insulin-dependent diabetes") and not T1DM_EXCL_RE.search("Non-insulin-dependent diabetes")
    assert HF_INDI_RE.search("CARDIAC FAILURE CHRONIC") and not HF_INDI_RE.search("TYPE 2 DIABETES MELLITUS")
    assert CKD_INDI_RE.search("CHRONIC KIDNEY DISEASE") and not CKD_INDI_RE.search("HEART FAILURE")
    assert T2DM_INDI_RE.search("TYPE 2 DIABETES MELLITUS") and not T2DM_INDI_RE.search("TYPE 1 DIABETES MELLITUS")

    # F. Synthetic multi-quarter ZIP streaming test (3-tier DELETE, dedup, PS DRUG_SEQ, self-comed exclusion)
    with tempfile.TemporaryDirectory() as td:
        z1 = Path(td) / "faers_ascii_2025q3.zip"
        z2 = Path(td) / "faers_ascii_2025q4.zip"
        with zipfile.ZipFile(z1, "w") as zf:
            zf.writestr("ASCII/DEMO25Q3.txt",
                "primaryid$caseid$caseversion$age$age_cod$sex$occp_cod$reporter_country$init_fda_dt$event_dt$mfr_sndr$rept_cod$fda_dt$mfr_num\n"
                "1001$500$1$65$YR$M$MD$US$20250710$20250701$TEST$EXP$20250801$TEST-1\n"
                "1002$501$1$70$YR$F$MD$NA$20250715$20250710$TEST$EXP$20250801$TEST-1\n"
                "1003$502$1$55$YR$M$CN$US$20250720$20250718$TEST$EXP$20250801$TEST-1\n"
            )
            zf.writestr("ASCII/DRUG25Q3.txt",
                "primaryid$drug_seq$role_cod$drugname$prod_ai$route\n"
                "1001$1$PS$INPEFA$SOTAGLIFLOZIN$ORAL\n"
                "1001$2$C$FUROSEMIDE$FUROSEMIDE$ORAL\n"
                "1002$1$PS$JARDIANCE$EMPAGLIFLOZIN$ORAL\n"
                "1003$1$PS$FARXIGA$DAPAGLIFLOZIN$ORAL\n"
            )
            zf.writestr("ASCII/INDI25Q3.txt",
                "primaryid$indi_drug_seq$indi_pt\n"
                "1001$1$Heart failure\n"
                "1001$2$Oedema\n"
            )
            zf.writestr("ASCII/THER25Q3.txt",
                "primaryid$dsg_drug_seq$start_dt$end_dt\n"
                "1001$1$20250601$20250701\n"
                "1001$2$20250101$20250701\n"
            )
            zf.writestr("ASCII/REAC25Q3.txt", "primaryid$pt\n1001$Diarrhoea\n1002$Diabetic ketoacidosis\n")
            zf.writestr("ASCII/OUTC25Q3.txt", "primaryid$outc_cod\n1001$HO\n")
        with zipfile.ZipFile(z2, "w") as zf:
            zf.writestr("ASCII/DEMO25Q4.txt",
                "primaryid$caseid$caseversion$age$age_cod$sex$occp_cod$reporter_country$init_fda_dt$event_dt$mfr_sndr$rept_cod$fda_dt$mfr_num\n"
                "10012$500$2$65$YR$M$MD$US$20250710$20250701$TEST$EXP$20250801$TEST-1\n"
                "1003$502$1$55$YR$M$CN$US$20250720$20250718$TEST$EXP$20250801$TEST-1\n"
            )
            zf.writestr("Deleted/DELETE25Q4.txt", "502\n999999\n")
            zf.writestr("ASCII/DRUG25Q4.txt",
                "primaryid$drug_seq$role_cod$drugname$prod_ai$route\n"
                "10012$1$PS$INPEFA$SOTAGLIFLOZIN$ORAL\n"
                "10012$2$C$FUROSEMIDE$FUROSEMIDE$ORAL\n"
            )
            zf.writestr("ASCII/INDI25Q4.txt", "primaryid$indi_drug_seq$indi_pt\n10012$1$Heart failure\n")
            zf.writestr("ASCII/THER25Q4.txt", "primaryid$dsg_drug_seq$start_dt$end_dt\n10012$1$20250601$20250701\n")
            zf.writestr("ASCII/REAC25Q4.txt", "primaryid$pt\n10012$Diarrhoea\n")
            zf.writestr("ASCII/OUTC25Q4.txt", "primaryid$outc_cod\n10012$DE\n")

        cases, meta = load_faers_archives([z1, z2])
        assert meta["delete_tier1_unique_ids"] == 2
        assert meta["delete_tier2_matched_demo_caseids"] == 1
        assert meta["delete_tier3_removed_demo_rows"] == 2
        assert meta["dedup_unique_cases"] == 2
        c500 = cases["10012"]
        assert c500["arm"] == "Sotagliflozin"
        assert "Loop_Diuretic" in c500["comeds"]
        assert c500["ther_dur_stop"] == [30]  # strictly PS drug_seq 1, NOT drug_seq 2
        assert cases["1002"]["country_cat"] == "Known_NonUS"

    # G. >85% missing-sex collinearity guard & ALL-parameter separation guard unit tests
    rng = np.random.default_rng(42)
    n_s = 120
    syn_df = pd.DataFrame({
        "exp": [1] * 60 + [0] * 60,
        "y": ([1] * 25 + [0] * 35) + ([1] * 10 + [0] * 50),
        "age": rng.normal(62, 10, n_s),
        "sex": ["UNK"] * 55 + ["M"] * 5 + ["M"] * 30 + ["F"] * 30,
        "country_cat": ["US"] * 80 + ["Known_NonUS"] * 40,
        "is_hcp": [True] * 90 + [False] * 30,
    })
    g_res = fit_guarded_glm(syn_df, "y", "exp")
    assert g_res["sex_guard_triggered"] is True
    assert "sex_male" not in g_res["covs_used"] and "sex_unk" not in g_res["covs_used"]

    # Quasi-separation on a nuisance covariate must fail ALL-parameter separation guard
    nuis = syn_df.copy()
    nuis["is_hcp"] = False
    nuis.loc[nuis.index[nuis.y == 1][::2], "is_hcp"] = True
    assert fit_guarded_glm(nuis, "y", "exp")["status"] == "SEPARATION_OR_NONCONVERGED"
    print("[PASS] Embedded FAERS production unit tests passed (OpenFDA, ISO-2, FDC exclusion, 3-tier DELETE, >85% sex guard, ALL-param separation guard)")


# ---------------------------------------------------------------------------
# 5. Main Analysis Pipeline
# ---------------------------------------------------------------------------
def build_case_dataframe(cases: dict[str, dict[str, Any]]) -> tuple[pd.DataFrame, dict[str, int]]:
    focal_rows = []
    bg_total = 0
    bg_counts = defaultdict(int)

    for pid, c in cases.items():
        pts = c["pts"]
        ep_flags = {}
        for ep_name, pt_set in ENDPOINTS.items():
            if ep_name == "Fatal Outcome (OUTC=DE)":
                ep_flags[ep_name] = int(c["fatal"])
            else:
                ep_flags[ep_name] = int(bool(pts & pt_set))

        if c["arm"] is None:
            bg_total += 1
            for ep_name, val in ep_flags.items():
                if val:
                    bg_counts[ep_name] += 1
        else:
            indis = c["ps_indis"]
            has_hf = any(bool(HF_INDI_RE.search(i)) for i in indis)
            has_ckd = any(bool(CKD_INDI_RE.search(i)) for i in indis)
            has_t2dm = any(bool(T2DM_INDI_RE.search(i)) for i in indis) and not any(bool(T1DM_EXCL_RE.search(i)) for i in indis)
            row = {
                "primaryid": pid,
                "caseid": c["caseid"],
                "quarter": c["quarter"],
                **{field: c[field] for field in ("caseversion", "mfr_sndr", "az_case_number", "rept_cod", "fda_dt", "occupation")},
                "death_pt": int("DEATH" in pts),
                "strict_hf": any(STRICT_HF_RE.search(i) for i in indis),
                "strict_ckd": has_ckd and any(STRICT_CKD_RE.search(i) for i in indis),
                "strict_amputation": int(bool(pts & (ENDPOINTS["Lower Limb Amputation [Composite]"] - {"AMPUTATION", "LIMB AMPUTATION"}))),
                "arm": c["arm"],
                "age": c["age"],
                "sex": c["sex"],
                "is_hcp": c["is_hcp"],
                "country_cat": c["country_cat"],
                "has_hf_indi": has_hf,
                "has_ckd_indi": has_ckd,
                "has_t2dm_indi": has_t2dm,
                "has_any_ps_indi": len(indis) > 0,
                "dur_stop_med": float(np.median(c["ther_dur_stop"])) if c["ther_dur_stop"] else np.nan,
                "dur_init_med": float(np.median(c["ther_dur_init"])) if c["ther_dur_init"] else np.nan,
            }
            for cm in COMED_PATTERNS:
                row[f"cm_{cm}"] = int(cm in c["comeds"])
            for ep_name, val in ep_flags.items():
                row[f"ep::{ep_name}"] = val
            focal_rows.append(row)

    bg_counts["__TOTAL__"] = bg_total
    return pd.DataFrame(focal_rows), dict(bg_counts)


def main() -> None:
    run_unit_tests()
    audit_fda_labels()

    zips = ensure_faers_zips()
    t0 = time.time()
    cases, meta = load_faers_archives(zips)
    print(f"[PASS] Loaded 5Q FAERS (2025Q3-2026Q3) in {time.time()-t0:.1f}s: {meta}")

    fdf, bg_counts = build_case_dataframe(cases)
    total_dedup = meta["dedup_unique_cases"]

    alexion_q3 = (fdf["quarter"] == "2025Q3") & (fdf["mfr_sndr"] == "ALEXION PHARMACEUTICALS")
    dapa = fdf[fdf["arm"] == "Dapagliflozin"].copy()
    dapa["us"] = dapa["country_cat"].eq("US")
    dapa["us_fatal"] = dapa["us"] & dapa["ep::Fatal Outcome (OUTC=DE)"].astype(bool)
    dapa["us_fatal_az_expedited"] = dapa["us_fatal"] & dapa["az_case_number"] & dapa["rept_cod"].eq("EXP")
    dapa["expedited"] = dapa["rept_cod"].eq("EXP")
    dapa["periodic"] = dapa["rept_cod"].eq("PER")
    dapa["missing_occupation"] = dapa["occupation"].eq("")
    dapa["august_v2"] = dapa["fda_dt"].str.startswith("202508") & dapa["caseversion"].eq(2)
    dapa["us_fatal_death_pt"] = dapa["us_fatal"] & dapa["death_pt"].eq(1)
    dapa["us_fatal_az_id"] = dapa["us_fatal"] & dapa["az_case_number"]
    dapa["august_v2_az_id"] = dapa["august_v2"] & dapa["az_case_number"]
    dapa.groupby(["quarter", "mfr_sndr"], dropna=False).agg(
        reports=("primaryid", "size"), us=("us", "sum"), expedited=("expedited", "sum"),
        periodic=("periodic", "sum"), missing_occupation=("missing_occupation", "sum"),
        death_pt=("death_pt", "sum"), us_fatal=("us_fatal", "sum"), august_v2=("august_v2", "sum"),
        august_v2_az_id=("august_v2_az_id", "sum"), us_fatal_az_id=("us_fatal_az_id", "sum"),
        us_fatal_death_pt=("us_fatal_death_pt", "sum"), us_fatal_az_expedited=("us_fatal_az_expedited", "sum"),
    ).to_csv(BASE_DIR / "faers_sglt_dapagliflozin_sender_audit.csv")

    arms_order = ["Sotagliflozin", "Canagliflozin", "Empagliflozin", "Dapagliflozin", "Selective_SGLT2_Pooled"]

    def get_arm_slice(df: pd.DataFrame, arm_name: str) -> pd.DataFrame:
        if arm_name == "Selective_SGLT2_Pooled":
            return df[df["arm"].isin(["Empagliflozin", "Dapagliflozin"])]
        return df[df["arm"] == arm_name]

    # Cohort audit CSV
    cohort_rows = []
    for arm in arms_order:
        sub = get_arm_slice(fdf, arm)
        n = len(sub)
        q_counts = sub["quarter"].value_counts().to_dict()
        cohort_rows.append({
            "arm": arm,
            "is_pooled_class": arm.endswith("_Pooled"),
            "n_cases": n,
            "n_2025q3": int(q_counts.get("2025Q3", 0)),
            "n_2025q4": int(q_counts.get("2025Q4", 0)),
            "n_2026q1": int(q_counts.get("2026Q1", 0)),
            "n_2026q2": int(q_counts.get("2026Q2", 0)),
            "n_2026q3": int(q_counts.get("2026Q3", 0)),
            "n_consumer": int(sub["occupation"].eq("CN").sum()),
            "n_occupation_missing": int(sub["occupation"].eq("").sum()),
            "n_physician": int(sub["occupation"].eq("MD").sum()),
            "n_strict_hf": int(sub["strict_hf"].sum()),
            "n_strict_ckd": int(sub["strict_ckd"].sum()),
            "n_hcp": int(sub["is_hcp"].sum()),
            "pct_hcp": round(100.0 * sub["is_hcp"].mean(), 1) if n else 0.0,
            "n_hf_indi": int(sub["has_hf_indi"].sum()),
            "pct_hf_indi": round(100.0 * sub["has_hf_indi"].mean(), 1) if n else 0.0,
            "n_ckd_indi": int(sub["has_ckd_indi"].sum()),
            "pct_ckd_indi": round(100.0 * sub["has_ckd_indi"].mean(), 1) if n else 0.0,
            "n_t2dm_indi": int(sub["has_t2dm_indi"].sum()),
            "pct_t2dm_indi": round(100.0 * sub["has_t2dm_indi"].mean(), 1) if n else 0.0,
            "n_us": int((sub["country_cat"] == "US").sum()),
            "n_known_nonus": int((sub["country_cat"] == "Known_NonUS").sum()),
            "n_eu_supranational": int((sub["country_cat"] == "Supranational_EU").sum()),
            "n_unassigned_country": int((sub["country_cat"] == "Unassigned_Code").sum()),
            "n_missing_country": int((sub["country_cat"] == "Missing").sum()),
            "median_age": round(float(sub["age"].median()), 1) if sub["age"].notna().any() else np.nan,
            "pct_missing_age": round(100.0 * sub["age"].isna().mean(), 1) if n else 0.0,
            "pct_female": round(100.0 * (sub["sex"] == "F").mean(), 1) if n else 0.0,
            "pct_missing_sex": round(100.0 * (sub["sex"] == "UNK").mean(), 1) if n else 0.0,
            "n_fatal": int(sub["ep::Fatal Outcome (OUTC=DE)"].sum()),
            "pct_fatal": round(100.0 * sub["ep::Fatal Outcome (OUTC=DE)"].mean(), 1) if n else 0.0,
            "faers_dedup_total": total_dedup,
            "delete_tier1_ids": meta["delete_tier1_unique_ids"],
            "delete_tier2_matched_cases": meta["delete_tier2_matched_demo_caseids"],
            "delete_tier3_removed_rows": meta["delete_tier3_removed_demo_rows"],
        })
    audit_df = pd.DataFrame(cohort_rows)
    audit_df.to_csv(BASE_DIR / "faers_sglt_cohort_audit.csv", index=False)
    print("\n--- FAERS SGLT Cohort Audit ---")
    print(audit_df[["arm", "n_cases", "pct_hcp", "n_hf_indi", "n_ckd_indi", "n_t2dm_indi", "n_us", "n_known_nonus", "median_age", "pct_missing_sex", "pct_fatal"]].to_string(index=False))

    # Therapy duration forensics (strictly PS DRUG_SEQ-linked THER; never 'onset')
    dur_rows = []
    for arm in arms_order:
        sub = get_arm_slice(fdf, arm)
        for ep_scope in ("All_PS_Cases", "Diabetic Ketoacidosis / Euglycaemic DKA [Composite]", "Diarrhoea (Pure PT)"):
            ss = sub if ep_scope == "All_PS_Cases" else sub[sub[f"ep::{ep_scope}"] == 1]
            s_stop = ss["dur_stop_med"].dropna()
            s_init = ss["dur_init_med"].dropna()
            dur_rows.append({
                "arm": arm,
                "endpoint_scope": ep_scope,
                "n_cases_total": len(ss),
                "n_with_start_to_stop": len(s_stop),
                "median_start_to_stop_days": round(float(s_stop.median()), 1) if len(s_stop) else np.nan,
                "iqr_start_to_stop_days": f"{s_stop.quantile(0.25):.1f}-{s_stop.quantile(0.75):.1f}" if len(s_stop) >= 4 else "",
                "n_with_start_to_init_fda": len(s_init),
                "median_start_to_init_fda_days": round(float(s_init.median()), 1) if len(s_init) else np.nan,
                "iqr_start_to_init_fda_days": f"{s_init.quantile(0.25):.1f}-{s_init.quantile(0.75):.1f}" if len(s_init) >= 4 else "",
                "duration_note": "Strictly PS DRUG_SEQ-linked THER start-to-stop/receipt duration (not clinical onset; FDA_DT fallback omitted)",
            })
    pd.DataFrame(dur_rows).to_csv(BASE_DIR / "faers_sglt_durations.csv", index=False)

    STRATA = {
        "Global_PS": lambda d: d,
        "Strict_HF": lambda d: d[d["strict_hf"]],
        "Strict_CKD": lambda d: d[d["strict_ckd"]],
        "Excl_2025Q3_Alexion_Sender": lambda d: d[~alexion_q3],
        "US_Excl_2025Q3_Alexion_Sender": lambda d: d[~alexion_q3 & d["country_cat"].eq("US")],
        "EU_Supranational": lambda d: d[d["country_cat"] == "Supranational_EU"],
        "HCP_Only": lambda d: d[d["is_hcp"]],
        "Excl_2025Q3_Surge": lambda d: d[d["quarter"] != "2025Q3"],
        "Heart_Failure_Restricted": lambda d: d[d["has_hf_indi"]],
        "CKD_Restricted": lambda d: d[d["has_ckd_indi"]],
        "T2DM_Restricted": lambda d: d[d["has_t2dm_indi"]],
        "US_REPORTER": lambda d: d[d["country_cat"] == "US"],
        "Known_NonUS_REPORTER": lambda d: d[d["country_cat"] == "Known_NonUS"],
        "Age_Ge60": lambda d: d[d["age"] >= 60.0],
    }

    PAIRWISE_CONTRASTS = [
        ("Sotagliflozin", "Selective_SGLT2_Pooled"),
        ("Sotagliflozin", "Empagliflozin"),
        ("Sotagliflozin", "Dapagliflozin"),
        ("Canagliflozin", "Selective_SGLT2_Pooled"),
        ("Canagliflozin", "Empagliflozin"),
        ("Canagliflozin", "Dapagliflozin"),
        ("Empagliflozin", "Dapagliflozin"),
        ("Sotagliflozin", "Canagliflozin"),
    ]

    res_rows = []
    mv_audit_rows = []

    # Background ROR/PRR/IC025 vs All_Other_FAERS in Global_PS
    all_focal_ep = {ep: int(fdf[f"ep::{ep}"].sum()) for ep in ENDPOINTS}
    for exp_arm in arms_order:
        esub = get_arm_slice(fdf, exp_arm)
        n1 = len(esub)
        n0 = total_dedup - n1
        tmp = []
        for ep in ENDPOINTS:
            a = int(esub[f"ep::{ep}"].sum())
            b = n1 - a
            c_tot = bg_counts.get(ep, 0) + all_focal_ep[ep] - a
            d_tot = n0 - c_tot
            m = compute_2x2_metrics(a, b, c_tot, d_tot)
            tmp.append({
                "stratum": "Global_PS",
                "contrast": f"{exp_arm}_vs_All_Other_FAERS",
                "exposed_arm": exp_arm,
                "comparator_arm": "All_Other_FAERS",
                "endpoint": ep,
                "n_exposed": n1, "events_exposed": a, "pct_exposed": round(100.0 * a / max(1, n1), 5),
                "n_comp": n0, "events_comp": c_tot, "pct_comp": round(100.0 * c_tot / max(1, n0), 2),
                "ror": round(m["ror"], 4), "ror_lo": round(m["ror_lo"], 4), "ror_hi": round(m["ror_hi"], 4),
                "prr": round(m["prr"], 4), "ic025": round(m["ic025"], 3), "p_fisher": m["p_fisher"],
                "adj_or": np.nan, "adj_lo": np.nan, "adj_hi": np.nan, "adj_p": np.nan, "glm_status": "BG_UNADJUSTED_ONLY",
            })
        _, qf, _, _ = multipletests([r["p_fisher"] for r in tmp], method="fdr_bh")
        for r, q in zip(tmp, qf):
            r["bh_q_fisher"] = float(q)
            r["bh_q_glm"] = np.nan
        res_rows.extend(tmp)

    # Active comparator contrasts with multivariable IRLS GLM across all 8 strata
    for s_name, s_fn in STRATA.items():
        sdf = s_fn(fdf)
        for exp_arm, cmp_arm in PAIRWISE_CONTRASTS:
            e_sub = get_arm_slice(sdf, exp_arm).copy()
            c_sub = get_arm_slice(sdf, cmp_arm).copy()
            n1, n0 = len(e_sub), len(c_sub)
            if n1 < 10 or n0 < 10:
                continue
            e_sub["__exp"] = 1
            c_sub["__exp"] = 0
            comb = pd.concat([e_sub, c_sub], ignore_index=True)
            tmp = []
            for ep in [*ENDPOINTS, "Strict Anatomical Lower-Limb Amputation"]:
                col = "strict_amputation" if ep.startswith("Strict Anatomical") else f"ep::{ep}"
                a = int(e_sub[col].sum()); b = n1 - a
                c = int(c_sub[col].sum()); d = n0 - c
                m = compute_2x2_metrics(a, b, c, d)
                g = fit_guarded_glm(comb, col, "__exp")
                tmp.append({
                    "stratum": s_name,
                    "contrast": f"{exp_arm}_vs_{cmp_arm}",
                    "exposed_arm": exp_arm,
                    "comparator_arm": cmp_arm,
                    "endpoint": ep,
                    "n_exposed": n1, "events_exposed": a, "pct_exposed": round(100.0 * a / n1, 5),
                    "n_comp": n0, "events_comp": c, "pct_comp": round(100.0 * c / n0, 5),
                    "ror": round(m["ror"], 4), "ror_lo": round(m["ror_lo"], 4), "ror_hi": round(m["ror_hi"], 4),
                    "prr": round(m["prr"], 4), "ic025": round(m["ic025"], 3), "p_fisher": m["p_fisher"],
                    "adj_or": round(g["adj_or"], 4) if pd.notna(g["adj_or"]) else np.nan,
                    "adj_lo": round(g["adj_lo"], 4) if pd.notna(g["adj_lo"]) else np.nan,
                    "adj_hi": round(g["adj_hi"], 4) if pd.notna(g["adj_hi"]) else np.nan,
                    "adj_p": g["adj_p"],
                    "glm_status": g["status"],
                })
                mv_audit_rows.append({
                    "stratum": s_name,
                    "contrast": f"{exp_arm}_vs_{cmp_arm}",
                    "endpoint": ep,
                    "n_total": len(comb),
                    "n_events": a + c,
                    "glm_status": g["status"],
                    "epv": round(g["epv"], 2) if "epv" in g and pd.notna(g["epv"]) else np.nan,
                    "epv_lt_5": (g["epv"] < 5.0) if "epv" in g and pd.notna(g["epv"]) else None,
                    "sex_guard_triggered": g["sex_guard_triggered"],
                    "covariates_retained": g["covs_used"],
                    "max_abs_grad": g.get("max_abs_grad", np.nan),
                    "adj_or": round(g["adj_or"], 4) if pd.notna(g["adj_or"]) else np.nan,
                    "adj_p": g["adj_p"],
                })
            # Preserve the prespecified 15-endpoint BH family. The strict endpoint is a separate sensitivity.
            strict = tmp.pop()
            strict["bh_q_fisher"] = np.nan
            strict["bh_q_glm"] = np.nan
            res_rows.append(strict)
            _, qf, _, _ = multipletests([r["p_fisher"] for r in tmp], method="fdr_bh")
            qg = multipletests([r["adj_p"] if pd.notna(r["adj_p"]) else 1.0 for r in tmp], method="fdr_bh")[1]
            for r, q, adjusted_q in zip(tmp, qf, qg):
                r["bh_q_fisher"] = float(q)
                r["bh_q_glm"] = float(adjusted_q) if pd.notna(r["adj_p"]) else np.nan
            res_rows.extend(tmp)

    res_df = pd.DataFrame(res_rows)
    res_df.to_csv(BASE_DIR / "faers_sglt_results.csv", index=False)
    mv_df = pd.DataFrame(mv_audit_rows)
    mv_df.to_csv(BASE_DIR / "faers_sglt_multivariable_audit.csv", index=False)

    # Within-arm co-medication calibration (Empagliflozin & Dapagliflozin) + 3 Negative Controls
    combo_rows = []
    WITHIN_SPECS = []
    for arm in ("Empagliflozin", "Dapagliflozin"):
        WITHIN_SPECS.extend([
            (arm, "cm_Loop_Diuretic", "Volume Depletion / Orthostatic Hypotension [Composite]", [], "Loop_VolDepl"),
            (arm, "cm_Loop_Diuretic", "Acute Kidney Injury [Composite]", [], "Loop_AKI"),
            (arm, "cm_Insulin", "Diabetic Ketoacidosis / Euglycaemic DKA [Composite]", [], "Insulin_DKA"),
            (arm, "cm_Insulin", "Hypoglycaemia [Composite]", [], "Insulin_Hypoglyc"),
            (arm, "cm_RAASi", "Acute Kidney Injury [Composite]", ["cm_Loop_Diuretic"], "RAASi_AKI"),
            (arm, "cm_RAASi", "Volume Depletion / Orthostatic Hypotension [Composite]", ["cm_Loop_Diuretic"], "RAASi_VolDepl"),
            (arm, "cm_GLP1RA", "Diabetic Ketoacidosis / Euglycaemic DKA [Composite]", ["cm_Insulin"], "GLP1RA_DKA"),
            (arm, "cm_GLP1RA", "Diarrhoea (Pure PT)", [], "GLP1RA_Diarrhoea"),
            (arm, "cm_GLP1RA", "Acute Kidney Injury [Composite]", ["cm_Loop_Diuretic"], "GLP1RA_AKI"),
            (arm, "cm_NegCtrl_Levothyroxine", "Volume Depletion / Orthostatic Hypotension [Composite]", ["cm_Loop_Diuretic"], "NegCtrl_VolDepl"),
            (arm, "cm_NegCtrl_Atorvastatin", "Acute Kidney Injury [Composite]", ["cm_Loop_Diuretic", "cm_RAASi"], "NegCtrl_AKI"),
            (arm, "cm_NegCtrl_Pantoprazole", "Diabetic Ketoacidosis / Euglycaemic DKA [Composite]", ["cm_Insulin"], "NegCtrl_DKA"),
            (arm, "cm_NegCtrl_Levothyroxine", "Diabetic Ketoacidosis / Euglycaemic DKA [Composite]", ["cm_Insulin"], "NegCtrl_DKA"),
            (arm, "cm_NegCtrl_Atorvastatin", "Diarrhoea (Pure PT)", ["cm_GLP1RA"], "NegCtrl_Diarrhoea"),
            (arm, "cm_NegCtrl_Pantoprazole", "Volume Depletion / Orthostatic Hypotension [Composite]", ["cm_Loop_Diuretic"], "NegCtrl_VolDepl"),
        ])

    for arm in ("Empagliflozin", "Dapagliflozin"):
        WITHIN_SPECS.append((arm, "cm_NegCtrl_Atorvastatin", "Acute Kidney Injury [Composite]", [], "No_Loop_RAASi"))
    WITHIN_SPECS.append(("Dapagliflozin", "cm_NegCtrl_Levothyroxine", "Volume Depletion / Orthostatic Hypotension [Composite]", ["cm_Loop_Diuretic"], "Excl_2025Q3_Alexion_Sender"))
    for arm, cm_col, ep, ext_covs, role in WITHIN_SPECS:
        sub = get_arm_slice(fdf[~alexion_q3] if role == "Excl_2025Q3_Alexion_Sender" else fdf, arm).copy()
        col = f"ep::{ep}"
        s1 = sub[sub[cm_col] == 1]
        s0 = sub[sub[cm_col] == 0]
        a, n1 = int(s1[col].sum()), len(s1)
        c, n0 = int(s0[col].sum()), len(s0)
        m = compute_2x2_metrics(a, n1 - a, c, n0 - c) if (n1 > 0 and n0 > 0) else {"ror": np.nan, "ror_lo": np.nan, "ror_hi": np.nan, "p_fisher": np.nan}
        g = fit_guarded_glm(sub, col, cm_col, extra_covs=ext_covs) if (n1 >= 5 and n0 >= 5) else {"adj_or": np.nan, "adj_lo": np.nan, "adj_hi": np.nan, "adj_p": np.nan, "status": "SMALL_CELL_UNADJUSTED"}
        combo_rows.append({
            "analysis_type": "Sensitivity_" + role if role in ("No_Loop_RAASi", "Excl_2025Q3_Alexion_Sender") else "Within_Arm_CoMedication",
            "arm_or_contrast": arm,
            "comed_factor": cm_col.replace("cm_", ""),
            "endpoint": ep,
            "hypothesis_role": role,
            "n_with_comed": n1, "events_with_comed": a, "pct_with_comed": round(100.0 * a / max(1, n1), 5),
            "n_without_comed": n0, "events_without_comed": c, "pct_without_comed": round(100.0 * c / max(1, n0), 5),
            "crude_or": round(m["ror"], 4) if pd.notna(m["ror"]) else np.nan,
            "crude_lo": round(m["ror_lo"], 4) if pd.notna(m["ror_lo"]) else np.nan,
            "crude_hi": round(m["ror_hi"], 4) if pd.notna(m["ror_hi"]) else np.nan,
            "p_fisher": m["p_fisher"],
            "adj_or_or_int_or": round(g["adj_or"], 4) if pd.notna(g["adj_or"]) else np.nan,
            "adj_lo": round(g["adj_lo"], 4) if pd.notna(g["adj_lo"]) else np.nan,
            "adj_hi": round(g["adj_hi"], 4) if pd.notna(g["adj_hi"]) else np.nan,
            "adj_p": g["adj_p"],
            "epv": round(g["epv"], 2) if "epv" in g and pd.notna(g["epv"]) else np.nan,
            "glm_status": g["status"],
        })

    # Explicit Multiplicative DDI Interaction GLMs (exposure + comed + exposure:comed + covariates)
    INTERACTION_SPECS = [
        ("Empagliflozin", "Dapagliflozin", "cm_Loop_Diuretic", "Volume Depletion / Orthostatic Hypotension [Composite]", "Int_Empa_vs_Dapa_x_Loop_VolDepl"),
        ("Empagliflozin", "Dapagliflozin", "cm_Loop_Diuretic", "Acute Kidney Injury [Composite]", "Int_Empa_vs_Dapa_x_Loop_AKI"),
        ("Empagliflozin", "Dapagliflozin", "cm_Insulin", "Diabetic Ketoacidosis / Euglycaemic DKA [Composite]", "Int_Empa_vs_Dapa_x_Insulin_DKA"),
        ("Empagliflozin", "Dapagliflozin", "cm_Insulin", "Hypoglycaemia [Composite]", "Int_Empa_vs_Dapa_x_Insulin_Hypoglyc"),
        ("Empagliflozin", "Dapagliflozin", "cm_RAASi", "Acute Kidney Injury [Composite]", "Int_Empa_vs_Dapa_x_RAASi_AKI"),
        ("Empagliflozin", "Dapagliflozin", "cm_GLP1RA", "Diabetic Ketoacidosis / Euglycaemic DKA [Composite]", "Int_Empa_vs_Dapa_x_GLP1RA_DKA"),
        ("Empagliflozin", "Dapagliflozin", "cm_GLP1RA", "Diarrhoea (Pure PT)", "Int_Empa_vs_Dapa_x_GLP1RA_Diarrhoea"),
        ("Sotagliflozin", "Selective_SGLT2_Pooled", "cm_Loop_Diuretic", "Volume Depletion / Orthostatic Hypotension [Composite]", "Int_Sota_vs_Sel_x_Loop_VolDepl"),
    ]
    for exp_arm, cmp_arm, cm_col, ep, role in INTERACTION_SPECS:
        e_sub = get_arm_slice(fdf, exp_arm).copy()
        c_sub = get_arm_slice(fdf, cmp_arm).copy()
        e_sub["__exp"] = 1
        c_sub["__exp"] = 0
        comb = pd.concat([e_sub, c_sub], ignore_index=True)
        comb["__int"] = comb["__exp"] * comb[cm_col]
        col = f"ep::{ep}"
        n_both = int(comb["__int"].sum())
        ev_both = int(comb.loc[comb["__int"] == 1, col].sum())
        g = fit_guarded_glm(comb, col, "__int", extra_covs=["__exp", cm_col]) if n_both >= 5 else {"adj_or": np.nan, "adj_lo": np.nan, "adj_hi": np.nan, "adj_p": np.nan, "status": "UNDERPOWERED_INTERACTION"}
        combo_rows.append({
            "analysis_type": "Multiplicative_DDI_Interaction_GLM",
            "arm_or_contrast": f"{exp_arm}_vs_{cmp_arm}",
            "comed_factor": cm_col.replace("cm_", ""),
            "endpoint": ep,
            "hypothesis_role": role,
            "n_with_comed": n_both, "events_with_comed": ev_both, "pct_with_comed": round(100.0 * ev_both / max(1, n_both), 2),
            "n_without_comed": len(comb) - n_both, "events_without_comed": int(comb[col].sum()) - ev_both,
            "pct_without_comed": round(100.0 * (int(comb[col].sum()) - ev_both) / max(1, len(comb) - n_both), 2),
            "crude_or": np.nan, "crude_lo": np.nan, "crude_hi": np.nan, "p_fisher": np.nan,
            "adj_or_or_int_or": round(g["adj_or"], 4) if pd.notna(g["adj_or"]) else np.nan,
            "adj_lo": round(g["adj_lo"], 4) if pd.notna(g["adj_lo"]) else np.nan,
            "adj_hi": round(g["adj_hi"], 4) if pd.notna(g["adj_hi"]) else np.nan,
            "adj_p": g["adj_p"],
            "epv": round(g["epv"], 2) if "epv" in g and pd.notna(g["epv"]) else np.nan,
            "glm_status": g["status"],
        })

    combo_df = pd.DataFrame(combo_rows)
    combo_df["bh_q"] = np.nan
    combo_df["bh_family_n"] = 0
    for atype in combo_df["analysis_type"].unique():
        mask = combo_df["analysis_type"] == atype
        pvals = combo_df.loc[mask, "adj_p"]
        qv = multipletests(pvals.fillna(1.0), method="fdr_bh")[1]
        combo_df.loc[mask, "bh_q"] = np.where(pvals.notna(), qv, np.nan)
        combo_df.loc[mask, "bh_family_n"] = int(mask.sum())
    combo_df.to_csv(BASE_DIR / "faers_sglt_combo_benchmark.csv", index=False)

    print("\n--- Key Global_PS, Excl_2025Q3_Surge & Heart_Failure_Restricted Active Comparisons ---")
    key_c = ["Sotagliflozin_vs_Selective_SGLT2_Pooled", "Canagliflozin_vs_Selective_SGLT2_Pooled", "Empagliflozin_vs_Dapagliflozin"]
    sub_p = res_df[(res_df["stratum"].isin(["Global_PS", "Excl_2025Q3_Surge", "Heart_Failure_Restricted"])) & (res_df["contrast"].isin(key_c))]
    for _, r in sub_p.iterrows():
        if r["endpoint"] in ("Diarrhoea (Pure PT)", "Diabetic Ketoacidosis / Euglycaemic DKA [Composite]", "Fournier's Gangrene (Pure PT)", "Lower Limb Amputation [Composite]", "Bone Fracture [Composite]", "Volume Depletion / Orthostatic Hypotension [Composite]", "Acute Kidney Injury [Composite]", "Ischaemic Stroke / TIA [Composite]", "Fatal Outcome (OUTC=DE)"):
            print(f"  {r['stratum']:24s} | {r['contrast']:39s} | {r['endpoint'][:28]:28s} | {int(r['events_exposed']):4d}/{int(r['n_exposed']):5d} vs {int(r['events_comp']):4d}/{int(r['n_comp']):5d} | ROR={r['ror']:6.2f} | adjOR={r['adj_or']} q={r['bh_q_glm']}")

    print("\n--- Within-Arm Co-Medication Calibration ---")
    print(combo_df[["analysis_type", "arm_or_contrast", "comed_factor", "endpoint", "events_with_comed", "n_with_comed", "adj_or_or_int_or", "bh_q", "glm_status"]].to_string(index=False))


if __name__ == "__main__":
    main()
