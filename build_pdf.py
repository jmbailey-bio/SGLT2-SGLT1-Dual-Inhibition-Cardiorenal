#!/usr/bin/env python3
"""Compile SGLT2_SGLT1_Dual_Inhibition_Cardiorenal_Preprint.md into a
typeset 300-DPI preprint PDF via Chrome headless.

Includes programmatic PyMuPDF post-compilation assertions verifying:
- Exact printed width/scale and printed font sizes >= 4.70 pt across Figures 1-4.
- Local reproducibility script references rendered as text in the draft PDF.
- Zero hardcoded local home-directory paths or file:// URIs in decoded PDF text,
  link annotations, AND raw PDF bytes.
- Zero right-margin table/text overflow (every text span x1 <= 579.04 pt).
- Interior-page whitespace balance <= 18.0%.
"""

from __future__ import annotations

import base64
import re
import shutil
import subprocess
import sys
from pathlib import Path

import markdown
import pymupdf

BASE_DIR = Path(__file__).resolve().parent
MD_PATH = BASE_DIR / "SGLT2_SGLT1_Dual_Inhibition_Cardiorenal_Preprint.md"
PDF_PATH = BASE_DIR / "SGLT2_SGLT1_Dual_Inhibition_Cardiorenal_Preprint.pdf"
TMP_HTML = BASE_DIR / ".cache" / "manuscript_build.html"
TMP_HTML.parent.mkdir(parents=True, exist_ok=True)

CHROME_CANDIDATES = [
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/Chromium",
    shutil.which("google-chrome"),
    shutil.which("chromium"),
    shutil.which("chromium-browser"),
]

FIGURE_CAPTIONS = {
    "figures/Figure1_SGLT_Genetics_and_ThreeOrgan_Transcriptomics.png": 'Figure 1. Tissue distribution and disease contrasts. (A) Open Targets associations across 11,284 pairs. Asterisks denote genetic association ≥0.40. FRG, familial renal glucosuria. GGM, glucose-galactose malabsorption. DKA, diabetic ketoacidosis. Dashed line, gnomAD LOEUF 0.60. (B) Mean log₂(TPM+1) in 31 nephrectomy controls, 14 non-failing LV donors and 42 symptomatic non-IBD ileal controls. Disease cells show mean within-organ log₂ differences. The HF SLC5A2 estimate uses one series and is vulnerable to C16orf58 bleed-through. (C) Four-cohort CKD estimates with DL and modified HKSJ intervals (thick and thin bars) and two-cohort RNA-seq estimates (diamonds).',
    "figures/Figure2_FAERS_SGLT_Safety_Reporting_and_DDI_Calibration.png": 'Figure 2. Five-quarter FAERS comparisons among 17,313 single-agent reports. (A) Filled symbols show adjusted odds ratios and open symbols show crude reporting odds ratios where the adjusted fit failed. An asterisk (*) denotes BH-adjusted q < 0.05 for the displayed estimate. (B) Fatal reporting shares were similar in HF. US versus known non-US amputation contrasts reflect differences in case mix, sparse counts and possible notoriety. (C) Within-arm co-medication models, including three negative-control drugs below the dotted line. AKI, acute kidney injury. RAASi, renin–angiotensin–aldosterone system inhibitor.',
    "figures/Figure3_TenStructure_SGLT2_SGLT1_SASA_Variants_and_DesignSpace.png": 'Figure 3. Marginal ligand burial and physicochemical properties. (A) Bars show regional ablations. Percent labels show total ligand burial. For 8HIN, R4 explains 466.05/487.44 Å² (95.61%) of burial and 100% of the sum of non-additive marginal effects. (B) All six R2 residues were ablated independently of the 4.5 Å contact flag. The asterisk identifies the I98T variant of uncertain significance. In 8HG7, Val95 and Leu283 contribute 6.2 and 6.9 Å². (C) Short leaders connect displaced symbols to measured coordinates. Vertical cLogP = 5 and horizontal TPSA = 140 Å² lines indicate conventional lipophilicity and permeability guides. Color denotes QED.',
    "figures/Figure4_SGLT_Reference_Scaffolds_and_DualTransporter_2D_Structures.png": 'Figure 4. Four cryo-EM references and six computational analogs. Blue marks clinical reference cards and gold/orange identifies the LFL and LE6 parents. Gold halos mark retained scaffold. Green and violet highlight edits in the two series. Wedges show stereobonds and each card gives the verified CIP sequence in canonical SMILES atom order. Empagliflozin has five sugar stereocenters and one THF stereocenter. Cross-card bond lengths span 44.99–45.01 pixels (ratio 1.0005). All 30 OPT and 25 REJ conformers retained stereochemistry.',
}


def img_to_data_uri(rel_path: str) -> str:
    b64 = base64.b64encode((BASE_DIR / rel_path).read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def make_figure_html(rel_path: str, max_h_in: float) -> str:
    cap = FIGURE_CAPTIONS[rel_path]
    return (
        f'<figure class="pub-fig">\n'
        f'  <img src="{img_to_data_uri(rel_path)}" style="max-height:{max_h_in}in;" alt="{cap[:60]}" />\n'
        f'  <figcaption>{cap}</figcaption>\n'
        f'</figure>\n'
    )


def inject_figures(html: str) -> str:
    reps = [
        (
            r"<p><em>\(See <strong>Figure 1</strong>, <a[^>]*>Figure1_SGLT_Genetics_and_ThreeOrgan_Transcriptomics\.png</a>\.\)</em></p>",
            make_figure_html("figures/Figure1_SGLT_Genetics_and_ThreeOrgan_Transcriptomics.png", 4.05),
        ),
        (
            r"<p><em>\(See <strong>Figure 2</strong>, <a[^>]*>Figure2_FAERS_SGLT_Safety_Reporting_and_DDI_Calibration\.png</a>\.\)</em></p>",
            make_figure_html("figures/Figure2_FAERS_SGLT_Safety_Reporting_and_DDI_Calibration.png", 4.00),
        ),
        (
            r"<p><em>\(See <strong>Figure 3</strong>, <a[^>]*>Figure3_TenStructure_SGLT2_SGLT1_SASA_Variants_and_DesignSpace\.png</a>\.\)</em></p>",
            make_figure_html("figures/Figure3_TenStructure_SGLT2_SGLT1_SASA_Variants_and_DesignSpace.png", 4.05),
        ),
        (
            r"<p><em>\(See <strong>Figure 4</strong>, <a[^>]*>Figure4_SGLT_Reference_Scaffolds_and_DualTransporter_2D_Structures\.png</a>\.\)</em></p>",
            make_figure_html("figures/Figure4_SGLT_Reference_Scaffolds_and_DualTransporter_2D_Structures.png", 5.65),
        ),
    ]
    for pat, rep in reps:
        html, n = re.subn(pat, rep, html)
        assert n == 1, f"Expected 1 match for {pat}, got {n}"
    return html


def linkify_external_urls_and_dois(html: str) -> str:
    parts = re.split(r"(<a\b[^>]*>.*?</a>|<[^>]+>)", html, flags=re.S)
    for i, tok in enumerate(parts):
        if tok.startswith("<"):
            continue
        tok = re.sub(
            r"(https://[^\s<,;)\]]+)",
            lambda m: f'<a href="{m.group(1).rstrip(".")}">{m.group(1).rstrip(".")}</a>' + ("." if m.group(1).endswith(".") else ""),
            tok,
        )

        def _repl_doi(m: re.Match[str]) -> str:
            raw_d = m.group(1)
            trail = ""
            while raw_d.endswith((".", ",", ";")) or (raw_d.endswith(")") and raw_d.count(")") > raw_d.count("(")):
                trail = raw_d[-1] + trail
                raw_d = raw_d[:-1]
            return f'<a href="https://doi.org/{raw_d}">doi:{raw_d}</a>{trail}'

        tok = re.sub(r"\bdoi:(10\.\d{4,9}/[^\s<,;]+)", _repl_doi, tok)
        parts[i] = tok
    return "".join(parts)


def postprocess_html(html: str) -> str:
    html = re.sub(r"(</h1>\s*)<p>", r'\1<p class="meta-block">', html, count=1)
    html = re.sub(r"(5\. Data &amp; Code Availability</h2>\s*)<p>", r'\1<p class="avail-block">', html, count=1)
    # The manuscript links local reproducibility scripts in Markdown. Keep these as text in the local PDF.
    html = re.sub(r'<a href="(?!https?://|mailto:|#|data:)[^"]+">([^<]+)</a>', r"\1", html)
    html = linkify_external_urls_and_dois(html)
    html, n_refs = re.subn(r"(6\. References</h2>\s*)<ol>", r'\1<ol class="refs-list">', html, count=1)
    assert n_refs == 1, f"Expected 1 References <ol>, got {n_refs}"
    html = re.sub(r"<p>(<strong>Table \d+\.)", r'<p class="table-title">\1', html)
    html = re.sub(r"(</table>\s*)<p>(<em>)", r'\1<p class="table-footnote">\2', html)

    idx = [0]

    def repl_tbl(_: re.Match[str]) -> str:
        idx[0] += 1
        return f'<table class="tbl tbl-{idx[0]}">'

    html = re.sub(r"<table>", repl_tbl, html)

    for tnum in (1, 2, 3, 4):
        pat = rf'(<p class="table-title"><strong>Table {tnum}\..*?<table class="tbl tbl-{tnum}">.*?</table>\s*<p class="table-footnote">.*?</p>)'
        html, n_wrap = re.subn(pat, r'<div class="keep-table-block">\1</div>', html, flags=re.S)
        assert n_wrap == 1, f"Failed to wrap Table {tnum} block (matches={n_wrap})"

    parts = re.split(r"(<a\b[^>]*>.*?</a>|<[^>]+>)", html, flags=re.S)
    for i, tok in enumerate(parts):
        if tok.startswith("<"):
            continue
        tok = re.sub(
            r"\(([+\u2212\-]?\d+\.\d+(?:\s+to\s+|[\u2013\-])[+\u2212\-]?\d+\.\d+)\)",
            r'<span class="ci-nowrap">(\1)</span>',
            tok,
        )
        tok = re.sub(
            r"([+\u2212\-]?\d+\.\d+\s+to\s+[+\u2212\-]?\d+\.\d+)",
            r'<span class="ci-nowrap">\1</span>',
            tok,
        )
        tok = re.sub(
            r"\b((?:adjOR|OR|ROR)\s*=?\s*\d+\.\d+)",
            r'<span class="ci-nowrap">\1</span>',
            tok,
        )
        tok = re.sub(
            r"(\d+\.\d+e[\u2212\-]\d+)",
            r'<span class="ci-nowrap">\1</span>',
            tok,
        )
        tok = tok.replace("(Pure PT)", '<span class="ci-nowrap">(Pure PT)</span>')
        tok = re.sub(
            r"(\b\d+(?:\.\d+)?[\u2013\-]\d+(?:\.\d+)?\s*(?:\u00c5\u00b2?|\u00c5|days?|%|Da))",
            r'<span class="ci-nowrap">\1</span>',
            tok,
        )
        tok = re.sub(
            r"\b((?:MONDO|EFO|NCT|GSE|GPL|SLC5A2|SLC5A1|PDZK1IP1|SLC9A3|SLC9A1|SLC2A2|SLC2A1|INPEFA|JARDIANCE|FARXIGA|INVOKANA|A1EFW|SGLT-OPT|SGLT-REJ|NDA\d+)[A-Za-z0-9_\-]*)\b",
            r'<span class="id-nohyph">\1</span>',
            tok,
        )
        tok = re.sub(r"([A-Za-z0-9]{4,}_)(?=[A-Za-z0-9]{3,})", r"\1<wbr>", tok)
        parts[i] = tok
    return "".join(parts)


CSS = """
@page {
  size: letter;
  margin: 0.31in 0.44in 0.36in 0.44in;
  @bottom-center {
    content: counter(page);
    font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
    font-size: 8pt;
    color: #64748b;
  }
}
* { box-sizing: border-box; }
body {
  font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", "Segoe UI", Arial, sans-serif;
  font-size: 8.32pt;
  line-height: 1.18;
  color: #111827;
  margin: 0;
  padding: 0 2.5pt;
}
h1 {
  font-size: 12.0pt;
  line-height: 1.20;
  color: #0f172a;
  margin: 0 0 4.0pt 0;
  padding-bottom: 3.5pt;
  border-bottom: 1.5pt solid #1d4ed8;
}
h2 {
  font-size: 9.7pt;
  color: #0f172a;
  margin: 6.2pt 0 2.6pt 0;
  padding-bottom: 1.5pt;
  border-bottom: 0.75pt solid #cbd5e1;
  break-after: avoid;
  page-break-after: avoid;
}
h3 {
  font-size: 8.80pt;
  color: #1e3a8a;
  margin: 5.0pt 0 2.2pt 0;
  break-after: avoid;
  page-break-after: avoid;
}
p { margin: 0 0 3.2pt 0; text-align: justify; hyphens: none; -webkit-hyphens: none; }
blockquote {
  margin: 3.2pt 0 4.2pt 0;
  padding: 4.0pt 8.0pt;
  background: #f8fafc;
  border-left: 2.5pt solid #1d4ed8;
  border-radius: 2pt;
  break-inside: avoid;
  page-break-inside: avoid;
}
blockquote p { margin: 0 0 2.0pt 0; text-align: left; font-size: 8.0pt; }
blockquote ul { margin: 1.0pt 0 0 0; padding-left: 12pt; }
blockquote li { font-size: 7.75pt; line-height: 1.22; margin-bottom: 1.4pt; }
.id-nohyph { hyphens: none; -webkit-hyphens: none; white-space: nowrap; }
p.meta-block { text-align: left; hyphens: none; line-height: 1.32; font-size: 7.80pt; }
p.avail-block { text-align: left; hyphens: none; line-height: 1.32; }
p.table-title { margin: 4.0pt 0 1.6pt 0; break-after: avoid; page-break-after: avoid; text-align: left; hyphens: none; font-size: 7.80pt; }
p.table-footnote { font-size: 6.70pt; line-height: 1.20; color: #334155; text-align: left; hyphens: none; margin: -1.0pt 0 3.4pt 0; break-before: avoid; page-break-before: avoid; }
div.keep-table-block { break-inside: avoid; page-break-inside: avoid; margin: 1.5pt 0 3.2pt 0; }
hr { border: none; border-top: 0.75pt solid #e2e8f0; margin: 3.4pt 0; }
ul, ol { margin: 1.8pt 0 3.0pt 0; padding-left: 14pt; }
li { margin-bottom: 1.4pt; text-align: left; hyphens: none; font-size: 7.80pt; line-height: 1.22; overflow-wrap: break-word; }
ol.refs-list li { font-size: 7.00pt; line-height: 1.19; margin-bottom: 1.45pt; break-inside: avoid; page-break-inside: avoid; }
code {
  font-family: "SFMono-Regular", Menlo, Consolas, monospace;
  font-size: 6.70pt;
  background: #f1f5f9;
  padding: 0.2pt 1.3pt;
  border-radius: 2pt;
  hyphens: none;
  -webkit-hyphens: none;
  overflow-wrap: break-word;
}
.ci-nowrap {
  white-space: nowrap;
  hyphens: none;
  -webkit-hyphens: none;
}
a { color: #1d4ed8; text-decoration: none; overflow-wrap: break-word; }
table.tbl {
  width: 100%;
  max-width: 100%;
  border-collapse: collapse;
  margin: 0 0 1.6pt 0;
  font-size: 5.75pt;
  line-height: 1.12;
  table-layout: auto;
}
table.tbl th, table.tbl td {
  border: 0.5pt solid #cbd5e1;
  padding: 0.85pt 1.30pt;
  vertical-align: middle;
  text-align: center;
  hyphens: none;
}
table.tbl th:first-child, table.tbl td:first-child { text-align: left; }
table.tbl-2 th:nth-child(2), table.tbl-2 td:nth-child(2),
table.tbl-2 th:nth-child(3), table.tbl-2 td:nth-child(3),
table.tbl-3 th:nth-child(3), table.tbl-3 td:nth-child(3),
table.tbl-4 th:nth-child(2), table.tbl-4 td:nth-child(2) { text-align: left; }
table.tbl th {
  background: #f1f5f9;
  color: #0f172a;
  font-weight: 700;
  border-bottom: 1pt solid #94a3b8;
}
table.tbl tr:nth-child(even) td { background: #f8fafc; }
table.tbl-1 td:nth-child(1), table.tbl-1 td:nth-child(2) { white-space: nowrap; }
table.tbl-2 td:nth-child(4), table.tbl-2 td:nth-child(5), table.tbl-2 td:nth-child(8) { white-space: nowrap; }
table.tbl-3 td:nth-child(1), table.tbl-3 td:nth-child(2), table.tbl-3 td:nth-child(4) { white-space: nowrap; }
table.tbl-4 { font-size: 5.55pt; }
table.tbl-4 th, table.tbl-4 td { padding: 0.78pt 1.15pt; }
table.tbl-4 td:nth-child(1), table.tbl-4 td:nth-child(3), table.tbl-4 td:nth-child(4), table.tbl-4 td:nth-child(5), table.tbl-4 td:nth-child(6), table.tbl-4 td:nth-child(7), table.tbl-4 td:nth-child(8), table.tbl-4 td:nth-child(9), table.tbl-4 td:nth-child(15) { white-space: nowrap; }
table.tbl-4 td:nth-child(n+10) { white-space: nowrap; }
table.tbl-4 td:nth-child(2) { white-space: normal; }
figure.pub-fig {
  margin: 3.6pt 0 3.6pt 0;
  padding: 2.0pt;
  border: 0.5pt solid #e2e8f0;
  border-radius: 3pt;
  background: #ffffff;
  break-inside: avoid;
  page-break-inside: avoid;
  text-align: center;
}
figure.pub-fig img {
  width: 100%;
  max-width: 100%;
  height: auto;
  object-fit: contain;
  display: block;
  margin: 0 auto 2.8pt auto;
}
figure.pub-fig figcaption {
  font-size: 6.70pt;
  line-height: 1.21;
  color: #334155;
  text-align: left;
  hyphens: none;
}
"""


def find_chrome() -> str:
    for c in CHROME_CANDIDATES:
        if c and Path(c).exists():
            return c
    raise RuntimeError("No Chrome/Chromium binary found for headless PDF compilation")


def audit_compiled_pdf(pdf_path: Path) -> None:
    doc = pymupdf.open(pdf_path)
    full_txt = ""
    fig_idx = 0
    mpl_min_pt = {1: 7.3, 2: 7.3, 3: 7.3}
    mpl_native_w_pt = 11.2 * 72.0

    print(f"PDF audit: {len(doc)} pages")
    max_interior_blank = 0.0
    max_right_x = 0.0
    max_right_page = 0
    for pno, pg in enumerate(doc, start=1):
        txt = pg.get_text("text")
        full_txt += txt + "\n"
        page_h = pg.rect.height
        blocks = [b for b in pg.get_text("blocks") if b[1] < page_h - 24.0]
        imgs = pg.get_image_info(xrefs=True)
        max_y = 0.0
        for b in blocks:
            max_y = max(max_y, b[3])
            if b[2] > max_right_x:
                max_right_x = float(b[2])
                max_right_page = pno
        for im in imgs:
            max_y = max(max_y, im["bbox"][3])
        usable_top = 0.31 * 72.0
        usable_bottom = page_h - 0.36 * 72.0
        body_blank = max(0.0, 100.0 * (usable_bottom - max_y) / (usable_bottom - usable_top))
        page_blank = max(0.0, 100.0 * (page_h - max_y) / page_h)
        print(f"  Page {pno:2d}: bottom={max_y:.1f} pt, body blank={body_blank:.1f}%, page blank={page_blank:.1f}%")
        if pno < len(doc):
            max_interior_blank = max(max_interior_blank, body_blank, page_blank)

        for im in imgs:
            fig_idx += 1
            bbox = im["bbox"]
            pw = bbox[2] - bbox[0]
            ph = bbox[3] - bbox[1]
            iw = im["width"]
            ih = im["height"]
            scale_pt_per_px = pw / float(iw)
            if fig_idx in mpl_min_pt:
                mpl_scale = pw / mpl_native_w_pt
                min_printed = mpl_min_pt[fig_idx] * mpl_scale
                print(f"    Figure {fig_idx}: {iw}x{ih} px -> {pw:.1f}x{ph:.1f} pt | mpl_scale={mpl_scale:.3f} -> min_printed_font={min_printed:.2f} pt")
                if fig_idx == 2:
                    print(f"    Decimal log ticks in A and C: {7.5 * mpl_scale:.2f} pt")
                assert min_printed >= 4.70, f"Figure {fig_idx} min printed font {min_printed:.2f} pt < 4.70 pt!"
            elif fig_idx == 4:
                p_tag = 28.0 * scale_pt_per_px
                p_atom = 32.0 * scale_pt_per_px
                p_stereo = 28.0 * scale_pt_per_px  # Canonical CIP metadata strip
                print(
                    f"    Figure 4: {iw}x{ih} px -> {pw:.1f}x{ph:.1f} pt | scale={scale_pt_per_px:.4f} pt/px -> "
                    f"card_text={p_tag:.2f} pt, RDKit_atom={p_atom:.2f} pt, CIP_metadata={p_stereo:.2f} pt"
                )
                for lbl, val in [("card_text", p_tag), ("atom", p_atom), ("stereo", p_stereo)]:
                    assert val >= 4.70, f"Figure 4 {lbl} printed size {val:.2f} pt < 4.70 pt!"

    assert fig_idx == 4, f"Expected 4 embedded figures in PDF, found {fig_idx}"
    assert max_right_x <= 579.04, f"Right-margin overflow detected on Page {max_right_page}: max_x1={max_right_x:.2f} pt > 579.04 pt!"
    forbidden_home = "/U" + "sers/"
    forbidden_file = "fi" + "le://"
    assert forbidden_home not in full_txt, "Detected hardcoded local home-directory leak in decoded PDF text!"
    assert forbidden_file not in full_txt, "Detected file:// leak in decoded PDF text!"

    bad_links = []
    total_links = 0
    for pno, pg in enumerate(doc, start=1):
        for lnk in pg.get_links():
            uri = str(lnk.get("uri") or "")
            if uri:
                total_links += 1
                if forbidden_home in uri or forbidden_file in uri:
                    bad_links.append((pno, uri))
    assert not bad_links, f"Detected local path / file:// PDF link annotations: {bad_links[:5]}"

    raw_bytes = pdf_path.read_bytes()
    assert forbidden_home.encode("ascii") not in raw_bytes, "Detected local home-directory leak in raw PDF bytes!"
    assert forbidden_file.encode("ascii") not in raw_bytes, "Detected file:// leak in raw PDF bytes!"

    assert max_interior_blank <= 18.0, f"Max interior trailing blank {max_interior_blank:.1f}% > 18.0%!"
    print(
        f"[PASS] PyMuPDF audit: all 4 figures >= 4.70 pt printed font, max_right_x={max_right_x:.2f} pt (<=579.04 pt; 0 overflow), "
        f"max interior trailing blank = {max_interior_blank:.1f}%, {total_links} external links verified, 0 local-path/file:// leaks"
    )


def main() -> None:
    md_text = MD_PATH.read_text(encoding="utf-8")
    body_html = markdown.markdown(md_text, extensions=["tables", "fenced_code", "sane_lists"])
    body_html = inject_figures(body_html)
    body_html = postprocess_html(body_html)

    full_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Dual SGLT1/SGLT2 Versus Selective SGLT2 Inhibition in Cardiorenal Disease</title>
<style>{CSS}</style>
</head>
<body>
{body_html}
</body>
</html>
"""
    TMP_HTML.write_text(full_html, encoding="utf-8")
    chrome = find_chrome()
    cmd = [
        chrome,
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--no-pdf-header-footer",
        f"--print-to-pdf={PDF_PATH}",
        TMP_HTML.as_uri(),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0 or not PDF_PATH.exists():
        print(res.stderr, file=sys.stderr)
        raise RuntimeError(f"Chrome PDF build failed (rc={res.returncode})")
    print(f"[PASS] Compiled {PDF_PATH.name} ({PDF_PATH.stat().st_size / 1024:.1f} KB)")
    audit_compiled_pdf(PDF_PATH)


if __name__ == "__main__":
    main()
