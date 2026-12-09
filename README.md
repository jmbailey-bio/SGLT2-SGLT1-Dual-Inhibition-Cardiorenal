# Dual SGLT1/SGLT2 Versus Selective SGLT2 Inhibition in Cardiorenal Disease: Renal-Intestinal-Cardiac Transcriptomics, FAERS Safety, and Cryo-EM Selectivity

Passed internal AI review (2026-12-07).

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24955649.svg)](https://doi.org/10.5281/zenodo.24955649)
[![Verified Reproducible](https://img.shields.io/badge/Verified-Reproducible-2ea44f)](PROOF_CERTIFICATE.json)
[![CI Verify](https://github.com/jmbailey-bio/SGLT2-SGLT1-Dual-Inhibition-Cardiorenal/actions/workflows/verify.yml/badge.svg)](https://github.com/jmbailey-bio/SGLT2-SGLT1-Dual-Inhibition-Cardiorenal/actions/workflows/verify.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Author:** Jacob M. Bailey (Independent Researcher) | **ORCID:** [0009-0000-6433-5772](https://orcid.org/0009-0000-6433-5772)  
**Preprint (Zenodo):** [10.5281/zenodo.24955649](https://doi.org/10.5281/zenodo.24955649) | [PDF](SGLT2_SGLT1_Dual_Inhibition_Cardiorenal_Preprint.pdf) | [Markdown Manuscript](SGLT2_SGLT1_Dual_Inhibition_Cardiorenal_Preprint.md)

## Overview

This repository provides a fully reproducible four-pillar translational study comparing dual SGLT1/SGLT2 inhibition (sotagliflozin) with selective SGLT2 inhibitors (empagliflozin, dapagliflozin, canagliflozin) across target genetics, three-organ human transcriptomics, five-quarter FDA FAERS pharmacovigilance forensics, ten human cryo-EM complexes, and stereochemistry-verified RDKit analog screening.

## Findings

- The 87 bulk RNA-seq controls included non-cancer kidney from tumor nephrectomies (22 GSE175759 and 9 GSE142025), non-failing LV (14) and symptomatic non-IBD pediatric ileum (42). Kidney co-expressed SLC5A2 and PDZK1IP1. The LV median SLC5A1:SLC5A2 ratio was 56.4×, a conservative lower bound given likely C16orf58 bleed-through (log-expression r = 0.983 in LV, 0.932 in ileum). Only 1/14 LV controls exceeded 1 TPM for PDZK1IP1.
- The 2025Q3 Alexion dapagliflozin submissions numbered 7,245, including 5,242 August version-2 reports retaining AstraZeneca case identifiers. Mortality reporting continued through 2026Q3. Removing this sender-quarter increased the US fatal reporting share from 52.68% to 55.02% and the levothyroxine–volume depletion adjusted OR from 2.52 to 3.63. HF-restricted fatal shares were 8.7% and 8.0%. US amputation contrasts are sensitive to denominator dilution and potential Section 5.5 notoriety. The known non-US comparison had only 1 vs. 10 events (EPV 1.83).
- Across nine liganded cryo-EM structures, MAP17 ablation changed burial by 0.000%. Sotagliflozin retained 6.171 Å² at Val95 and 6.917 Å² at Leu283 (13.088 Å² combined, second among four gliflozins), despite minimum distances of 4.57 and 4.95 Å. Its C6-SMe subpocket included Val286 (10.33 Å²), Ser287 (6.42 Å²) and Ser460 (10.87 Å²). The R2 region ablation was highest at 83.53 Å².
- Empagliflozin has five sugar stereocenters and one THF stereocenter. All 30 OPT conformers and 25 REJ conformers retained stereochemistry (55 total). Transfer clashes in occluded 7YNI reflect the conformational mismatch with outward-open inhibitor structures.

## Reproduction

The verified environment used CPython 3.12.16, Chrome/Chromium for headless PDF printing and the following Python packages. Run from the directory containing the manuscript.

```bash
python3.12 -B -m venv .cache/venv
.cache/venv/bin/python -B -m pip install biopython==1.88 numpy==2.5.5 pandas==3.1.2 scipy==1.18.1 statsmodels==0.15.0 requests==2.34.2 rdkit==2026.9.3 matplotlib==3.11.2 pillow==13.0.0 markdown==3.11.4 pymupdf==2.2
.cache/venv/bin/python -B geo_sglt_cardiorenal_atlas.py
.cache/venv/bin/python -B faers_sglt_cardiorenal_analysis.py
.cache/venv/bin/python -B pdb_sglt_selectivity_sasa.py
.cache/venv/bin/python -B validate_sglt_analogs_rdkit.py
.cache/venv/bin/python -B make_sglt_figures.py
.cache/venv/bin/python -B build_pdf.py
```

All scripts fetch primary public data automatically (Open Targets v4, ClinicalTrials.gov v2, UniProt, MyVariant.info, ClinVar, NCBI GEO, FDA Drugs@FDA, DailyMed SPL XML, FDA FAERS quarterly ASCII ZIPs, and RCSB PDB/CCD).

## License

MIT License — see [LICENSE](LICENSE).
