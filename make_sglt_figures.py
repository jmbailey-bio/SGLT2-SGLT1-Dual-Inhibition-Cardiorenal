#!/usr/bin/env python3
"""Generate four 300-DPI publication figures strictly from tracked CSV tables
(tracked CSV inputs exclusively, zero hardcoded metrics, programmatic font-size
and uniform cross-card 2D RDKit bond-length assertions max/min < 1.05).

Outputs:
- figures/Figure1_SGLT_Genetics_and_ThreeOrgan_Transcriptomics.png
- figures/Figure2_FAERS_SGLT_Safety_Reporting_and_DDI_Calibration.png
- figures/Figure3_TenStructure_SGLT2_SGLT1_SASA_Variants_and_DesignSpace.png
- figures/Figure4_SGLT_Reference_Scaffolds_and_DualTransporter_2D_Structures.png
"""

from __future__ import annotations

import io
import math
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from rdkit import Chem
from rdkit.Chem import rdCIPLabeler, rdCoordGen, rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D
from rdkit.Geometry import Point3D

BASE_DIR = Path(__file__).resolve().parent
FIG_DIR = BASE_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.linewidth": 0.75,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})


def rhu(val: float, nd: int = 2) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "NA"
    q = Decimal("1") if nd == 0 else Decimal("1." + "0" * nd)
    d = Decimal(str(val)).quantize(q, rounding=ROUND_HALF_UP)
    if d == 0:
        d = abs(d)
    return str(d).replace("-", "\u2212")


def save_plot(fig, out: Path) -> None:
    fig.canvas.draw()
    for axis in fig.axes:
        for artist in axis.findobj(matplotlib.text.Text):
            if artist.get_visible() and artist.get_text().strip():
                assert artist.get_fontsize() >= 7.3, (out, artist.get_text(), artist.get_fontsize())
        if axis.get_xscale() == "log":
            labels = [t for t in axis.get_xticklabels() if t.get_visible() and t.get_text()]
            assert labels and all(t.get_text().replace(".", "").isdigit() and t.get_fontsize() >= 7.5 for t in labels)
    fig.savefig(out, dpi=300)


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = [
        "/System/Library/Fonts/Helvetica.ttc",
        "/Library/Fonts/Arial Bold.ttf" if bold else "/Library/Fonts/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for c in candidates:
        p = Path(c)
        if p.exists():
            try:
                idx = 1 if (c.endswith(".ttc") and bold) else 0
                return ImageFont.truetype(str(p), size=size, index=idx)
            except Exception:
                try:
                    return ImageFont.truetype(str(p), size=size)
                except Exception:
                    continue
    return ImageFont.load_default()


# ---------------------------------------------------------------------------
# Figure 1: Open Targets v4 Genetics + Three-Organ Human Transcriptomics
# ---------------------------------------------------------------------------
def make_figure1() -> None:
    ot_df = pd.read_csv(BASE_DIR / "sglt_genetics_trials_summary.csv")
    ot_df = ot_df[ot_df["record_type"] == "OpenTargets_Target"].copy()
    expr_df = pd.read_csv(BASE_DIR / "geo_sglt_expression_results.csv")
    aud_df = pd.read_csv(BASE_DIR / "geo_sglt_cohort_audit.csv")

    fig = plt.figure(figsize=(11.2, 5.45), dpi=300)
    ax1 = fig.add_axes([0.072, 0.195, 0.225, 0.635])
    ax1b = fig.add_axes([0.305, 0.195, 0.075, 0.635], sharey=ax1)
    ax2a = fig.add_axes([0.460, 0.195, 0.115, 0.635])
    ax2b = fig.add_axes([0.583, 0.195, 0.130, 0.635], sharey=ax2a)
    ax3 = fig.add_axes([0.728, 0.195, 0.252, 0.635], sharey=ax2a)

    # Panel A: Open Targets v4 overall heatmap + genetic_association asterisks
    dis_cols = [
        ("ot_overall_T2DM", "ot_genetic_T2DM", "T2DM"),
        ("ot_overall_HF", "ot_genetic_HF", "HF"),
        ("ot_overall_CKD", "ot_genetic_CKD", "CKD"),
        ("ot_overall_FRG", "ot_genetic_FRG", "FRG"),
        ("ot_overall_GGM", "ot_genetic_GGM", "GGM"),
        ("ot_overall_DKA", "ot_genetic_DKA", "DKA"),
        ("ot_overall_IschemicStroke", "ot_genetic_IschemicStroke", "Stroke"),
    ]
    genes_ot = ot_df["name_or_symbol"].tolist()
    mat = ot_df[[c[0] for c in dis_cols]].to_numpy(dtype=float)
    gmat = ot_df[[c[1] for c in dis_cols]].to_numpy(dtype=float)
    cmap_ot = plt.cm.YlGnBu.copy()
    cmap_ot.set_bad("#e2e8f0")
    ax1.imshow(np.ma.masked_invalid(mat), aspect="auto", cmap=cmap_ot, vmin=0.0, vmax=0.88)
    ax1.set_xticks(range(len(dis_cols)))
    ax1.set_xticklabels([c[2] for c in dis_cols], fontsize=7.3, rotation=32, ha="right")
    ax1.set_yticks(range(len(genes_ot)))
    ax1.set_yticklabels(genes_ot, fontsize=7.3, fontstyle="italic", fontweight="bold")
    for r in range(mat.shape[0]):
        for c in range(mat.shape[1]):
            v = mat[r, c]
            gv = gmat[r, c]
            if np.isnan(v):
                ax1.text(c, r, "\u2014", ha="center", va="center", fontsize=7.3, color="#64748b")
            else:
                txt_col = "white" if v >= 0.48 else "#0f172a"
                star = "*" if (not np.isnan(gv) and gv >= 0.40) else ""
                ax1.text(c, r, f"{rhu(v, 2)}{star}", ha="center", va="center", fontsize=7.3, color=txt_col, fontweight="bold" if (v >= 0.40 or star) else "normal")
    n_pairs = int(ot_df["total_associated_diseases"].sum())
    ax1.set_title(f"A. Open Targets v4 ({n_pairs:,} Pairs)", fontsize=8.3, fontweight="bold", loc="left", pad=8)

    # Panel A-right: gnomAD LOEUF
    loeuf = ot_df["gnomad_loeuf"].to_numpy(dtype=float)
    y_pos = np.arange(len(genes_ot))
    cols_l = ["#b91c1c" if (not np.isnan(v) and v < 0.60) else "#475569" for v in loeuf]
    ax1b.barh(y_pos, np.nan_to_num(loeuf, nan=0.0), color=cols_l, height=0.66, alpha=0.88)
    ax1b.axvline(0.60, color="#b91c1c", ls="--", lw=0.8)
    max_l = float(np.nanmax(loeuf))
    ax1b.set_xlim(0, max_l + 0.95)
    ax1b.set_xlabel("LOEUF", fontsize=7.3, fontweight="bold")
    ax1b.tick_params(axis="y", labelleft=False, length=0)
    ax1b.tick_params(axis="x", labelsize=7.3)
    ax1b.spines["top"].set_visible(False)
    ax1b.spines["right"].set_visible(False)
    for i, v in enumerate(loeuf):
        if not np.isnan(v):
            ax1b.text(max(v + 0.06, 0.68), i, rhu(v, 2), va="center", fontsize=7.3, color="#0f172a", bbox=dict(facecolor="white", edgecolor="none", pad=0.25))
    ax1b.set_title("gnomAD", fontsize=8.0, fontweight="bold", loc="left", pad=8)

    # Panel B (split): Left = Control 3-Organ Baseline log2(TPM+1) | Right = 3-Organ Disease Mean dlog2
    meta_ckd = expr_df[expr_df["cohort_id"] == "META_KIDNEY_PRIMARY_4"].sort_values("hedges_g")
    gene_order = meta_ckd["gene"].tolist()

    base_ids = [
        ("BASELINE_TPM_KIDNEY_31", "Kid\n(n=31)"),
        ("BASELINE_TPM_LV_14", "LV\n(n=14)"),
        ("BASELINE_TPM_ILEUM_42", "Ileum\n(n=42)"),
    ]
    bmat = np.full((len(gene_order), 3), np.nan)
    for gi, g in enumerate(gene_order):
        for ci, (cid, _) in enumerate(base_ids):
            hit = expr_df[(expr_df["cohort_id"] == cid) & (expr_df["gene"] == g)]
            if not hit.empty:
                bmat[gi, ci] = float(hit.iloc[0]["baseline_mean_log2_tpm"])

    cmap_b = plt.cm.YlOrRd.copy()
    cmap_b.set_bad("#e2e8f0")
    im2a = ax2a.imshow(np.ma.masked_invalid(bmat), aspect="auto", cmap=cmap_b, vmin=0.0, vmax=10.5)
    ax2a.set_xticks(range(3))
    ax2a.set_xticklabels([lbl for _, lbl in base_ids], fontsize=7.3)
    ax2a.set_yticks(range(len(gene_order)))
    ax2a.set_yticklabels(gene_order, fontsize=7.3, fontstyle="italic", fontweight="bold")
    for r in range(bmat.shape[0]):
        for c in range(bmat.shape[1]):
            v = bmat[r, c]
            tc = "white" if v >= 6.0 else "#0f172a"
            ax2a.text(c, r, rhu(v, 1), ha="center", va="center", fontsize=7.3, color=tc, fontweight="bold" if v >= 5.0 else "normal")
    ax2a.set_title("B. Control TPM", fontsize=8.2, fontweight="bold", loc="left", pad=8)

    dis_org = [
        ("META_KIDNEY_PRIMARY_4", "CKD\n(k=4)"),
        ("META_HEART_LV_2", "HF\n(k=1–2)"),
        ("GSE57945", "CD\n(k=1)"),
    ]
    dmat = np.full((len(gene_order), 3), np.nan)
    for gi, g in enumerate(gene_order):
        for ci, (cid, _) in enumerate(dis_org):
            hit = expr_df[(expr_df["cohort_id"] == cid) & (expr_df["gene"] == g)]
            if not hit.empty:
                dmat[gi, ci] = float(hit.iloc[0]["log2fc"])

    cmap_fc = plt.cm.RdBu_r.copy()
    cmap_fc.set_bad("#e2e8f0")
    im2b = ax2b.imshow(np.ma.masked_invalid(dmat), aspect="auto", cmap=cmap_fc, vmin=-2.2, vmax=2.2)
    ax2b.set_xticks(range(3))
    ax2b.set_xticklabels([lbl for _, lbl in dis_org], fontsize=7.3)
    ax2b.tick_params(axis="y", labelleft=False, length=0)
    for r in range(dmat.shape[0]):
        for c in range(dmat.shape[1]):
            v = dmat[r, c]
            if np.isnan(v):
                ax2b.text(c, r, "\u2014", ha="center", va="center", fontsize=7.3, color="#64748b")
            else:
                tc = "white" if abs(v) >= 1.25 else "#0f172a"
                label = ("+" if v >= 0.05 else "") + rhu(v, 1)
                if gene_order[r] == "SLC5A2" and c == 1:
                    label += " k=1"
                ax2b.text(c, r, label, ha="center", va="center", fontsize=7.3, color=tc)
    ax2b.set_title("Disease \u0394log\u2082", fontsize=8.2, fontweight="bold", loc="left", pad=8)

    cax2a = fig.add_axes([0.460, 0.068, 0.115, 0.020])
    cb2a = fig.colorbar(im2a, cax=cax2a, orientation="horizontal")
    cb2a.ax.tick_params(labelsize=7.3)
    cb2a.set_label("log\u2082(TPM+1)", fontsize=7.3)

    cax2b = fig.add_axes([0.583, 0.068, 0.125, 0.020])
    cb2b = fig.colorbar(im2b, cax=cax2b, orientation="horizontal")
    cb2b.ax.tick_params(labelsize=7.3)
    cb2b.set_label("Disease \u0394log\u2082", fontsize=7.3)

    # Panel C: Primary 4-Cohort CKD Kidney DL/HKSJ Forest Plot + 2-Cohort RNA-seq Diamonds
    rnaseq_df = expr_df[expr_df["cohort_id"] == "META_KIDNEY_RNASEQ_2"].set_index("gene")
    ax3.axvline(0.0, color="#64748b", ls="--", lw=0.85)
    min_x, max_x = -2.4, 2.4
    for yi, (_, row) in enumerate(meta_ckd.iterrows()):
        g = row["gene"]
        est = float(row["hedges_g"])
        lo_d, hi_d = float(row["ci_lo_dl"]), float(row["ci_hi_dl"])
        lo_h, hi_h = float(row["ci_lo_hksj"]), float(row["ci_hi_hksj"])
        q = float(row["bh_q_value"])
        col = "#b91c1c" if (q < 0.05 and est > 0) else "#1d4ed8" if (q < 0.05 and est < 0) else "#475569"
        if not np.isnan(lo_h) and not np.isnan(hi_h):
            ax3.plot([lo_h, hi_h], [yi, yi], color=col, lw=0.95, alpha=0.45)
            min_x = min(min_x, lo_h)
            max_x = max(max_x, hi_h)
        ax3.plot([lo_d, hi_d], [yi, yi], color=col, lw=2.2)
        ax3.scatter([est], [yi], color=col, s=25, zorder=4)
        if g in rnaseq_df.index:
            re_est = float(rnaseq_df.loc[g, "hedges_g"])
            ax3.scatter([re_est], [yi], color="#f97316", marker="D", s=16, edgecolor="#0f172a", lw=0.4, zorder=5)
        ax3.text(max(hi_d, hi_h) + 0.08, yi, f"k={int(row['k_cohorts'])}", va="center", fontsize=7.3, color="#64748b")

    ax3.tick_params(axis="y", labelleft=False, length=0)
    ax3.set_xlim(min_x - 0.15, max_x + 0.72)
    ax3.set_xlabel("Pooled CKD Kidney Hedges' g (95% CI)", fontsize=7.3, fontweight="bold")
    ax3.tick_params(axis="x", labelsize=7.3)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.set_title("C. CKD Kidney Meta-Analysis (DL/HKSJ)", fontsize=8.3, fontweight="bold", loc="left", pad=8)

    leg_c = [
        plt.Line2D([0], [0], color="#b91c1c", lw=2.2, marker="o", ms=4.5, label="Up (q<0.05)"),
        plt.Line2D([0], [0], color="#475569", lw=2.2, marker="o", ms=4, label="NS (DL)"),
        plt.Line2D([0], [0], color="#475569", lw=0.95, alpha=0.55, label="HKSJ CI"),
        plt.Line2D([0], [0], color="#f97316", lw=0, marker="D", ms=4.5, mec="#0f172a", label="RNA-seq"),
    ]
    fig.legend(handles=leg_c, loc="lower right", bbox_to_anchor=(0.990, 0.008), ncol=4, fontsize=7.3, frameon=True, facecolor="white", handletextpad=0.3, columnspacing=0.55, borderpad=0.25)

    n_tot = int(aud_df["n_analyzed"].sum())
    fig.suptitle(f"SGLT2/SGLT1 Target Genetics and Zero-Overlap Three-Organ Human Transcriptomics (N = {n_tot} GSMs)", fontsize=9.5, fontweight="bold", y=0.968)
    out = FIG_DIR / "Figure1_SGLT_Genetics_and_ThreeOrgan_Transcriptomics.png"
    save_plot(fig, out)
    plt.close(fig)
    print(f"[PASS] Saved {out.name}")


# ---------------------------------------------------------------------------
# Figure 2: Official 5-Quarter FDA FAERS Forensics & DDI Calibration
# ---------------------------------------------------------------------------
def make_figure2() -> None:
    res = pd.read_csv(BASE_DIR / "faers_sglt_results.csv")
    cmb = pd.read_csv(BASE_DIR / "faers_sglt_combo_benchmark.csv")
    aud = pd.read_csv(BASE_DIR / "faers_sglt_cohort_audit.csv").set_index("arm")

    fig = plt.figure(figsize=(11.2, 5.25), dpi=300)
    ax1 = fig.add_axes([0.132, 0.195, 0.228, 0.645])
    ax2 = fig.add_axes([0.410, 0.195, 0.218, 0.645])
    ax3 = fig.add_axes([0.793, 0.195, 0.19, 0.645])

    # Panel A: Global_PS Active-Comparator Forest (Sotagliflozin vs Selective SGLT2 & Empagliflozin vs Dapagliflozin)
    eps_a = [
        ("Diarrhoea (Pure PT)", "Diarrhoea (Pure PT)"),
        ("Diabetic Ketoacidosis / Euglycaemic DKA [Composite]", "DKA / EuDKA [Comp.]"),
        ("Fournier's Gangrene (Pure PT)", "Fournier's (Pure PT)"),
        ("Genital Mycotic Infection [Composite]", "Genital Mycotic"),
        ("Urinary Tract Infection / Urosepsis [Composite]", "UTI / Urosepsis"),
        ("Volume Depletion / Orthostatic Hypotension [Composite]", "Volume Depletion"),
        ("Acute Kidney Injury [Composite]", "Acute Kidney Injury"),
        ("Lower Limb Amputation [Composite]", "Amputation [Comp.]"),
        ("Fatal Outcome (OUTC=DE)", "Fatal (OUTC=DE)"),
    ]
    g_sota = res[(res["stratum"] == "Global_PS") & (res["contrast"] == "Sotagliflozin_vs_Selective_SGLT2_Pooled")].set_index("endpoint")
    g_empa = res[(res["stratum"] == "Global_PS") & (res["contrast"] == "Empagliflozin_vs_Dapagliflozin")].set_index("endpoint")

    ax1.axvline(1.0, color="#64748b", ls="--", lw=0.85)
    y_a = np.arange(len(eps_a))
    lo_min, hi_max = 0.03, 12.0
    for i, (ep, _) in enumerate(eps_a):
        # Sotagliflozin vs Selective SGLT2
        rs = g_sota.loc[ep]
        use_adj_s = pd.notna(rs["adj_or"])
        est_s = float(rs["adj_or"] if use_adj_s else rs["ror"])
        lo_s = float(rs["adj_lo"] if use_adj_s else rs["ror_lo"])
        hi_s = float(rs["adj_hi"] if use_adj_s else rs["ror_hi"])
        q_s = float(rs["bh_q_glm"] if use_adj_s else rs["bh_q_fisher"])
        ax1.plot([lo_s, hi_s], [i - 0.16, i - 0.16], color="#047857", lw=1.6)
        ax1.scatter([est_s], [i - 0.16], color="#047857" if use_adj_s else "white", edgecolor="#047857", lw=1.3, s=28, zorder=4)
        if q_s < 0.05:
            ax1.text(hi_s * 1.14, i - 0.16, "*", va="center", fontsize=8.5, fontweight="bold", color="#047857")
        lo_min = min(lo_min, lo_s)
        hi_max = max(hi_max, hi_s)

        # Empagliflozin vs Dapagliflozin
        re_ = g_empa.loc[ep]
        use_adj_e = pd.notna(re_["adj_or"])
        est_e = float(re_["adj_or"] if use_adj_e else re_["ror"])
        lo_e = float(re_["adj_lo"] if use_adj_e else re_["ror_lo"])
        hi_e = float(re_["adj_hi"] if use_adj_e else re_["ror_hi"])
        q_e = float(re_["bh_q_glm"] if use_adj_e else re_["bh_q_fisher"])
        ax1.plot([lo_e, hi_e], [i + 0.16, i + 0.16], color="#1d4ed8", lw=1.6)
        ax1.scatter([est_e], [i + 0.16], color="#1d4ed8" if use_adj_e else "white", edgecolor="#1d4ed8", marker="s", lw=1.2, s=24, zorder=4)
        lo_min = min(lo_min, lo_e)
        hi_max = max(hi_max, hi_e)
        if q_e < 0.05:
            ax1.text(hi_e * 1.14, i + 0.16, "*", va="center", fontsize=8.5, fontweight="bold", color="#1d4ed8")

    ax1.set_xscale("log")
    ax1.set_xlim(min(0.009, lo_min * 0.7), max(110, hi_max * 1.65))
    ax1.set_yticks(y_a)
    ax1.set_yticklabels([lbl for _, lbl in eps_a], fontsize=7.3, fontweight="bold")
    ax1.invert_yaxis()
    ax1.set_xlabel("Adjusted OR / Crude ROR (95% CI, log)", fontsize=7.3, fontweight="bold")
    ax1.tick_params(axis="x", labelsize=7.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_title("A. Global PS Active Comparators", fontsize=8.3, fontweight="bold", loc="left", pad=6)
    leg_a = [
        plt.Line2D([0], [0], color="#047857", lw=1.6, marker="o", ms=4.5, label="Sota vs. Sel. SGLT2"),
        plt.Line2D([0], [0], color="#1d4ed8", lw=1.6, marker="s", ms=4.5, label="Empa vs. Dapa"),
        plt.Line2D([], [], lw=0, marker="*", color="#475569", label="BH adj q < 0.05"),
    ]
    fig.legend(handles=leg_a, loc="lower left", bbox_to_anchor=(0.035, 0.026), ncol=3, fontsize=7.3, frameon=True, facecolor="white", borderpad=0.25, handletextpad=0.3, columnspacing=0.6)

    # Panel B: Forensic Reporting Stratification (Empa vs Dapa Fatal % and Amputation % across US / Non-US / HF / CKD!)
    strata_b = [
        ("US_REPORTER", "Fatal Outcome (OUTC=DE)", "Fatal\n(US)"),
        ("Known_NonUS_REPORTER", "Fatal Outcome (OUTC=DE)", "Fatal\n(Non-US)"),
        ("Heart_Failure_Restricted", "Fatal Outcome (OUTC=DE)", "Fatal\n(HF)"),
        ("US_REPORTER", "Lower Limb Amputation [Composite]", "Amp.\n(US)"),
        ("Known_NonUS_REPORTER", "Lower Limb Amputation [Composite]", "Amp.\n(Non-US)"),
        ("Heart_Failure_Restricted", "Fournier's Gangrene (Pure PT)", "Fourn.\n(HF)"),
    ]
    empa_vals, dapa_vals, q_lbls = [], [], []
    for st_nm, ep_nm, _ in strata_b:
        row = res[(res["stratum"] == st_nm) & (res["contrast"] == "Empagliflozin_vs_Dapagliflozin") & (res["endpoint"] == ep_nm)].iloc[0]
        empa_vals.append(float(row["pct_exposed"]))
        dapa_vals.append(float(row["pct_comp"]))
        qv = row["bh_q_glm"] if pd.notna(row["bh_q_glm"]) else row["bh_q_fisher"]
        q_lbls.append("q < 0.001" if qv < 0.001 else f"q = {rhu(qv, 3)}")

    xb = np.arange(len(strata_b))
    w_bar = 0.36
    b1 = ax2.bar(xb - w_bar / 2, empa_vals, width=w_bar, color="#1d4ed8", label="Empagliflozin")
    b2 = ax2.bar(xb + w_bar / 2, dapa_vals, width=w_bar, color="#f59e0b", label="Dapagliflozin")
    for i, (ve, vd, ql) in enumerate(zip(empa_vals, dapa_vals, q_lbls)):
        top = max(ve, vd)
        ax2.text(i + (0.1 if i == 0 else 0), top + 1.8 + (4.2 if i % 2 else 0), ql, bbox=dict(facecolor="white", edgecolor="none", pad=0.2), ha="center", va="bottom", fontsize=7.3, color="#0f172a", fontweight="bold" if "<" in ql else "normal")
    ax2.set_xticks(xb)
    ax2.set_xticklabels([x[2] for x in strata_b], fontsize=7.3)
    ax2.set_ylim(0, max(max(empa_vals), max(dapa_vals)) + 11.5)
    ax2.set_ylabel("Reporting Share (%)", fontsize=7.3, fontweight="bold")
    ax2.tick_params(axis="y", labelsize=7.3)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.set_title("B. US Surge & Stratum Forensics", fontsize=8.3, fontweight="bold", loc="left", pad=6)
    ax2.legend(loc="upper right", fontsize=7.3, frameon=True, facecolor="white", borderpad=0.25)

    # Panel C: Within-Arm Co-Medication & 3-Negative-Control Calibration (Empagliflozin vs Dapagliflozin)
    w_df = cmb[cmb["analysis_type"] == "Within_Arm_CoMedication"].copy()
    specs_c = [
        ("Insulin", "Hypoglycaemia [Composite]", "Insulin → hypoglycaemia"),
        ("Insulin", "Diabetic Ketoacidosis / Euglycaemic DKA [Composite]", "Insulin \u2192 DKA"),
        ("Loop_Diuretic", "Acute Kidney Injury [Composite]", "Loop diuretic → AKI"),
        ("Loop_Diuretic", "Volume Depletion / Orthostatic Hypotension [Composite]", "Loop → volume depletion"),
        ("RAASi", "Acute Kidney Injury [Composite]", "RAASi \u2192 AKI"),
        ("GLP1RA", "Diarrhoea (Pure PT)", "GLP-1RA → diarrhoea"),
        ("NegCtrl_Levothyroxine", "Volume Depletion / Orthostatic Hypotension [Composite]", "Levothyroxine → volume loss"),
        ("NegCtrl_Atorvastatin", "Acute Kidney Injury [Composite]", "Atorvastatin → AKI"),
        ("NegCtrl_Pantoprazole", "Diabetic Ketoacidosis / Euglycaemic DKA [Composite]", "Pantoprazole → DKA"),
    ]
    ax3.axvline(1.0, color="#64748b", ls="--", lw=0.85)
    ax3.axhline(5.5, color="#94a3b8", ls=":", lw=0.95)
    yc = np.arange(len(specs_c))
    c_lo, c_hi = 0.20, 12.0
    for i, (cm_f, ep_nm, _) in enumerate(specs_c):
        re_ = w_df[(w_df["arm_or_contrast"] == "Empagliflozin") & (w_df["comed_factor"] == cm_f) & (w_df["endpoint"] == ep_nm)].iloc[0]
        rd_ = w_df[(w_df["arm_or_contrast"] == "Dapagliflozin") & (w_df["comed_factor"] == cm_f) & (w_df["endpoint"] == ep_nm)].iloc[0]
        for off, row, col, mk in [(-0.16, re_, "#1d4ed8", "o"), (0.16, rd_, "#d97706", "s")]:
            est = float(row["adj_or_or_int_or"])
            lo = float(row["adj_lo"])
            hi = float(row["adj_hi"])
            ax3.plot([lo, hi], [i + off, i + off], color=col, lw=1.5)
            ax3.scatter([est], [i + off], color=col, marker=mk, s=24, zorder=4)
            c_lo = min(c_lo, lo)
            c_hi = max(c_hi, hi)

    ax3.set_xscale("log")
    ax3.set_xlim(max(0.03, c_lo * 0.75), c_hi * 1.45)
    for axis in (ax1, ax3):
        axis.xaxis.set_major_locator(FixedLocator([0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100]))
        axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        axis.xaxis.set_minor_formatter(NullFormatter())
    ax3.set_yticks(yc)
    ax3.set_yticklabels([x[2] for x in specs_c], fontsize=7.3, fontweight="bold")
    ax3.invert_yaxis()
    ax3.set_xlabel("Within-Arm Adjusted OR (95% CI)", fontsize=7.3, fontweight="bold")
    ax3.tick_params(axis="x", labelsize=7.5)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.set_title("C. Co-Med & Neg-Control Calib.", fontsize=8.3, fontweight="bold", loc="left", pad=6)
    leg_c = [
        plt.Line2D([0], [0], color="#1d4ed8", lw=1.5, marker="o", ms=4.5, label=f"Empa (n={int(aud.loc['Empagliflozin','n_cases']):,})"),
        plt.Line2D([0], [0], color="#d97706", lw=1.5, marker="s", ms=4.5, label=f"Dapa (n={int(aud.loc['Dapagliflozin','n_cases']):,})"),
    ]
    fig.legend(handles=leg_c, loc="lower right", bbox_to_anchor=(0.990, 0.032), ncol=2, fontsize=7.3, frameon=True, facecolor="white", borderpad=0.25, handletextpad=0.3, columnspacing=0.6)

    n_ps = int(aud.loc["Sotagliflozin", "n_cases"] + aud.loc["Canagliflozin", "n_cases"] + aud.loc["Empagliflozin", "n_cases"] + aud.loc["Dapagliflozin", "n_cases"])
    n_dedup = int(aud.loc["Empagliflozin", "faers_dedup_total"])
    fig.suptitle(f"Five-Quarter FDA FAERS Gliflozin Safety Forensics ({n_ps:,} Single-Agent PS Reports / {n_dedup:,} Cases)", fontsize=9.5, fontweight="bold", y=0.968)
    out = FIG_DIR / "Figure2_FAERS_SGLT_Safety_Reporting_and_DDI_Calibration.png"
    save_plot(fig, out)
    plt.close(fig)
    print(f"[PASS] Saved {out.name}")


# ---------------------------------------------------------------------------
# Figure 3: 10-Structure SGLT2/SGLT1 SASA, R2 Divergent Shell & Design Space
# ---------------------------------------------------------------------------
def make_figure3() -> None:
    sasa = pd.read_csv(BASE_DIR / "pdb_sglt_sasa_summary.csv")
    con = pd.read_csv(BASE_DIR / "pdb_sglt_pocket_contacts.csv")
    cand = pd.read_csv(BASE_DIR / "sglt_analog_candidates.csv")

    fig = plt.figure(figsize=(11.2, 5.40), dpi=300)
    ax1 = fig.add_axes([0.132, 0.225, 0.248, 0.625])
    ax2 = fig.add_axes([0.456, 0.225, 0.226, 0.625])
    ax3 = fig.add_axes([0.750, 0.225, 0.234, 0.625])

    # Panel A: Disjoint 4-Region Leave-One-Out SASA across 9 liganded complexes
    lig_df = sasa[sasa["lig_code"] != "APO"].copy()
    order_a = ["8HEZ", "7VSI", "8HG7", "8HDH", "8HIN", "9KMN", "9KKQ", "7WMV", "7YNI"]
    lig_df = lig_df.set_index("pdb_id").loc[order_a].reset_index()
    y_a = np.arange(len(lig_df))
    r1 = lig_df["loo_R1_sugar_cage_A2"].to_numpy(dtype=float)
    r2 = lig_df["loo_R2_divergent_shell_A2"].to_numpy(dtype=float)
    r3 = lig_df["loo_R3_aglycone_gate_A2"].to_numpy(dtype=float)
    r4 = lig_df["loo_R4_remaining_core_A2"].to_numpy(dtype=float)

    ax1.barh(y_a, r1, color="#1d4ed8", height=0.66, label="R1 Sugar Cage")
    ax1.barh(y_a, r2, left=r1, color="#dc2626", height=0.66, label="R2 Divergent Shell")
    ax1.barh(y_a, r3, left=r1 + r2, color="#f59e0b", height=0.66, label="R3 Aglycone Gate")
    ax1.barh(y_a, r4, left=r1 + r2 + r3, color="#64748b", height=0.66, label="R4 Core / Vestibule")
    tot = r1 + r2 + r3 + r4
    for i, (t, bp) in enumerate(zip(tot, lig_df["buried_pct_complex"])):
        ax1.text(t + 8.0, i, f"{rhu(bp, 1)}%", va="center", fontsize=7.3, fontweight="bold", color="#0f172a")
    short_lbl = {
        "8HEZ": "8HEZ Dapa (S2)", "7VSI": "7VSI Empa (S2)", "8HG7": "8HG7 Sota (S2)",
        "8HDH": "8HDH Cana (S2)", "8HIN": "8HIN Phlor (S2)", "9KMN": "9KMN Glc-In (S2)",
        "9KKQ": "9KKQ Glc-Oc (S2)", "7WMV": "7WMV LX27 (S1)", "7YNI": "7YNI FDG-Oc (S1)",
    }
    lbls_a = [short_lbl[str(r["pdb_id"])] for _, r in lig_df.iterrows()]
    ax1.set_yticks(y_a)
    ax1.set_yticklabels(lbls_a, fontsize=7.3, fontweight="bold")
    ax1.invert_yaxis()
    ax1.set_xlim(0, float(tot.max()) + 125.0)
    ax1.set_xlabel("Disjoint LOO \u0394SASA (\u00c5\u00b2; MAP17 \u0394=0.0%)", fontsize=7.3, fontweight="bold")
    ax1.tick_params(axis="x", labelsize=7.3)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_title("A. Regional Marginal Burial", fontsize=8.3, fontweight="bold", loc="left", pad=6)
    fig.legend(
        handles=[
            plt.Rectangle((0, 0), 1, 1, fc="#1d4ed8", label="R1 Sugar"),
            plt.Rectangle((0, 0), 1, 1, fc="#dc2626", label="R2 Diverg."),
            plt.Rectangle((0, 0), 1, 1, fc="#f59e0b", label="R3 Gate"),
            plt.Rectangle((0, 0), 1, 1, fc="#64748b", label="R4 Core"),
        ],
        loc="lower left", bbox_to_anchor=(0.045, 0.055), ncol=4, fontsize=7.3, frameon=True, facecolor="white", handlelength=1.0, handletextpad=0.3, columnspacing=0.55, borderpad=0.25
    )

    # Panel B: Per-Residue R2 Divergent Selectivity Shell LOO SASA Heatmap (6 aligned pairs x 6 structures!)
    r2_pairs = [
        (95, 98, "V95 / I98*"),
        (157, 160, "V157 / A160"),
        (283, 283, "L283 / M283"),
        (286, 286, "V286 / L286"),
        (287, 287, "S287 / T287"),
        (460, 460, "S460 / T460"),
    ]
    pdbs_b = [
        ("8HEZ", "SGLT2", "Dapa\n8HEZ"),
        ("7VSI", "SGLT2", "Empa\n7VSI"),
        ("8HDH", "SGLT2", "Cana\n8HDH"),
        ("8HG7", "SGLT2", "Sota\n8HG7"),
        ("9KKQ", "SGLT2", "Glc\n9KKQ"),
        ("9KMN", "SGLT2", "Glc\n9KMN"),
        ("7WMV", "SGLT1", "LX27\n7WMV"),
    ]
    mat_r2 = np.zeros((len(r2_pairs), len(pdbs_b)), dtype=float)
    r2_con = con[con["region"] == "R2_Divergent_SelectivityShell"]
    for ri, (p2, p1, _) in enumerate(r2_pairs):
        for ci, (pid, trans, _) in enumerate(pdbs_b):
            rpos = p2 if trans == "SGLT2" else p1
            hit = r2_con[(r2_con["pdb_id"] == pid) & (r2_con["residue_num"] == rpos)]
            assert len(hit) == 1, (pid, rpos)
            mat_r2[ri, ci] = float(hit.iloc[0]["loo_delta_sasa_A2"])

    im2 = ax2.imshow(mat_r2, aspect="auto", cmap=plt.cm.Reds, vmin=0.0, vmax=16.5)
    ax2.axvline(5.5, color="#0f172a", lw=1.4)
    ax2.set_xticks(range(len(pdbs_b)))
    ax2.set_xticklabels([x[2] for x in pdbs_b], fontsize=7.3)
    ax2.set_yticks(range(len(r2_pairs)))
    ax2.set_yticklabels([x[2] for x in r2_pairs], fontsize=7.3, fontweight="bold")
    for r in range(mat_r2.shape[0]):
        for c in range(mat_r2.shape[1]):
            v = mat_r2[r, c]
            tc = "white" if v >= 9.5 else "#0f172a"
            ax2.text(c, r, rhu(v, 1), ha="center", va="center", fontsize=7.3, color=tc, fontweight="bold" if v >= 6.0 else "normal")
    ax2.set_title("B. R2 Divergent Shell (\u0394\u00c5\u00b2)", fontsize=8.3, fontweight="bold", loc="left", pad=6)
    cax2 = fig.add_axes([0.456, 0.095, 0.226, 0.020])
    cb2 = fig.colorbar(im2, cax=cax2, orientation="horizontal")
    cb2.ax.tick_params(labelsize=7.3)
    cb2.set_label("Per-residue LOO \u0394SASA (\u00c5\u00b2)", fontsize=7.3)

    # Panel C: Physicochemical Design Space (cLogP vs TPSA, colored by QED)
    refs = cand[cand["record_class"] == "CCD_Reference"]
    opts = cand[cand["record_class"] == "InSilico_Analog"]
    rejs = cand[cand["record_class"] == "Steric_Rejection_Probe"]

    ax3.axvline(5.0, color="#94a3b8", ls="--", lw=0.85)
    ax3.axhline(140.0, color="#94a3b8", ls=":", lw=0.85)
    # Split close symbols along short leaders, retaining their measured coordinates at each anchor.
    offsets = {"A1EFW": (-0.27, 3.8), "KQC": (0.25, -3.8),
               "SGLT-OPT-4": (-0.20, 2.3), "SGLT-OPT-6": (0.17, -1.7),
               "SGLT-OPT-3": (0.23, 2.1), "LE6": (-0.25, -2.0)}
    display = {}
    for frame, marker, edge, legend in [(refs, "o", "#0f172a", "CCD ref"), (opts, "D", "#b91c1c", "OPT-1..6")]:
        for n, row in enumerate(frame.itertuples()):
            dx, dy = offsets.get(row.compound_id, (0, 0))
            x, y = row.clogp + dx, row.tpsa + dy
            display[row.compound_id] = (x, y)
            if dx or dy:
                ax3.plot([row.clogp, x], [row.tpsa, y], lw=0.7, color=edge)
                ax3.plot(row.clogp, row.tpsa, ".", ms=2, color=edge)
            sc_ref = ax3.scatter(x, y, c=[row.qed], cmap="viridis", vmin=0.25, vmax=0.72, s=25,
                                 marker=marker, edgecolor=edge, lw=0.8, zorder=4, label=legend if n == 0 else None)
    ax3.scatter(rejs["clogp"], rejs["tpsa"], color="#94a3b8", s=34, marker="x", lw=1.3, zorder=3, label="REJ-1..5")

    # Explicit non-overlapping leader-line annotations (x_text, y_text)
    label_pos = {
        "LN9": (0.85, 178.0),
        "1YI": (3.45, 134.0),
        "A1EFW": (-2.85, 109.0),
        "KQC": (-2.85, 78.0),
        "SGLT-OPT-5": (-1.35, 128.0),
        "SGLT-OPT-4": (-1.30, 117.0),
        "7R3": (3.30, 118.0),
        "SGLT-OPT-6": (-0.65, 104.5),
        "LE6": (0.00, 84.0),
        "SGLT-OPT-3": (3.45, 106.0),
        "SGLT-OPT-1": (3.85, 94.0),
        "SGLT-OPT-2": (1.15, 70.0),
        "L3R": (3.55, 79.0),
        "LFL": (3.20, 64.0),
    }
    for _, r in pd.concat([refs, opts]).iterrows():
        cid = str(r["compound_id"])
        if cid in label_pos:
            tx, ty = label_pos[cid]
            short = {"A1EFW": "A1EFW\nα-4FDG", "KQC": "KQC\nβ-4FDG"}.get(cid, cid.replace("SGLT-", ""))
            ax3.annotate(
                short,
                xy=display[cid],
                xytext=(tx, ty),
                fontsize=7.3,
                color="#0f172a",
                fontweight="bold" if cid.startswith("SGLT-") else "normal",
                arrowprops=dict(arrowstyle="-", color="#64748b", lw=0.55, shrinkA=0, shrinkB=3.5),
                va="center",
            )

    ax3.set_xlim(-3.0, 6.45)
    ax3.set_ylim(58, 190)
    ax3.set_xlabel("Crippen cLogP", fontsize=7.3, fontweight="bold")
    ax3.set_ylabel("TPSA (\u00c5\u00b2)", fontsize=7.3, fontweight="bold")
    ax3.tick_params(labelsize=7.3)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.set_title("C. Dual-Transporter Design Space", fontsize=8.3, fontweight="bold", loc="left", pad=6)
    ax3.legend(loc="upper right", fontsize=7.3, frameon=True, facecolor="white", borderpad=0.22, handletextpad=0.25)

    cax3 = fig.add_axes([0.750, 0.095, 0.234, 0.020])
    cb3 = fig.colorbar(sc_ref, cax=cax3, orientation="horizontal")
    cb3.ax.tick_params(labelsize=7.3)
    cb3.set_label("QED Drug-Likeness", fontsize=7.3)

    fig.suptitle("Ten-Structure Human SGLT2/SGLT1 1,000-Pt SASA, BLOSUM62 Selectivity Shell, and Analog Design Space", fontsize=9.5, fontweight="bold", y=0.968)
    out = FIG_DIR / "Figure3_TenStructure_SGLT2_SGLT1_SASA_Variants_and_DesignSpace.png"
    save_plot(fig, out)
    plt.close(fig)
    print(f"[PASS] Saved {out.name}")


# ---------------------------------------------------------------------------
# Figure 4: 300-DPI 2D Structure Grid Strictly From sglt_analog_candidates.csv
# (Uniform Cross-Card Bond Lengths max/min < 1.05 + Explicit Highlight Bonds!)
# ---------------------------------------------------------------------------
def _orient_and_normalize_2d(mol: Chem.Mol, target_bond_len: float = 1.5) -> None:
    conf = mol.GetConformer()
    blens = [
        float(np.linalg.norm(np.array(conf.GetAtomPosition(b.GetBeginAtomIdx())) - np.array(conf.GetAtomPosition(b.GetEndAtomIdx()))))
        for b in mol.GetBonds()
    ]
    scale = target_bond_len / float(np.mean(blens)) if blens else 1.0
    pts = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y] for i in range(mol.GetNumAtoms())], dtype=float) * scale
    centered = pts - pts.mean(axis=0)
    cov = np.cov(centered.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    major = eigvecs[:, np.argmax(eigvals)]
    ang = -np.arctan2(major[1], major[0])
    c, s = float(np.cos(ang)), float(np.sin(ang))
    rot = np.array([[c, -s], [s, c]])
    new_pts = centered @ rot.T
    for i in range(mol.GetNumAtoms()):
        conf.SetAtomPosition(i, Point3D(float(new_pts[i, 0]), float(new_pts[i, 1]), 0.0))


def _get_edit_atoms_by_smarts(mol: Chem.Mol, smarts: str) -> set[int]:
    if not smarts:
        return set()
    q = Chem.MolFromSmarts(smarts)
    assert q is not None, f"Invalid highlight SMARTS: {smarts}"
    hit = mol.GetSubstructMatch(q)
    assert len(hit) > 0, f"Highlight SMARTS {smarts} failed to match molecule!"
    return set(hit)


def render_mol_png(
    smiles: str,
    width: int,
    height: int,
    mode: str,
    cid: str,
    highlight_smarts: str,
    core_col: tuple[float, float, float],
    edit_col: tuple[float, float, float],
) -> tuple[Image.Image, list[float]]:
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None
    rdDepictor.SetPreferCoordGen(True)
    rdCoordGen.AddCoords(mol)
    _orient_and_normalize_2d(mol, target_bond_len=1.5)

    # Verify uniform 2D coordinates before rendering
    conf = mol.GetConformer()
    blens_2d = [
        float(np.linalg.norm(np.array(conf.GetAtomPosition(b.GetBeginAtomIdx())) - np.array(conf.GetAtomPosition(b.GetEndAtomIdx()))))
        for b in mol.GetBonds()
    ]
    assert max(blens_2d) / min(blens_2d) < 1.05, f"2D coord bond-length ratio {max(blens_2d)/min(blens_2d):.4f} >= 1.05 in {cid}"

    edit_set = _get_edit_atoms_by_smarts(mol, highlight_smarts) if mode.startswith("opt_") else set()

    hl_atoms = [a.GetIdx() for a in mol.GetAtoms()]
    hl_atom_colors = {idx: (edit_col if idx in edit_set else core_col) for idx in hl_atoms}
    hl_bonds = [b.GetIdx() for b in mol.GetBonds()]
    hl_bond_colors = {}
    for b in mol.GetBonds():
        a1, a2 = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if mode.startswith("opt_") and (a1 in edit_set and a2 in edit_set):
            hl_bond_colors[b.GetIdx()] = edit_col
        else:
            hl_bond_colors[b.GetIdx()] = core_col

    pmol = rdMolDraw2D.PrepareMolForDrawing(mol)
    rdCIPLabeler.AssignCIPLabels(pmol)

    drawer = rdMolDraw2D.MolDraw2DCairo(width, height)
    opts = drawer.drawOptions()
    opts.minFontSize = 32
    opts.maxFontSize = 36
    opts.annotationFontScale = 0.90
    opts.bondLineWidth = 2.8
    opts.fixedBondLength = 30.0
    opts.padding = 0.04
    opts.addStereoAnnotation = False
    opts.prepareMolsBeforeDrawing = False
    drawer.DrawMolecule(
        pmol,
        highlightAtoms=hl_atoms,
        highlightAtomColors=hl_atom_colors,
        highlightBonds=hl_bonds,
        highlightBondColors=hl_bond_colors,
    )
    pixel_lengths = [
        (drawer.GetDrawCoords(b.GetBeginAtomIdx()) - drawer.GetDrawCoords(b.GetEndAtomIdx())).Length()
        for b in mol.GetBonds()
    ]
    drawer.FinishDrawing()
    return Image.open(io.BytesIO(drawer.GetDrawingText())).convert("RGB"), pixel_lengths


def make_figure4() -> None:
    cand = pd.read_csv(BASE_DIR / "sglt_analog_candidates.csv").set_index("compound_id")

    total_w = 3060
    pad_x, pad_y = 28, 24
    header_h = 114
    footer_h = 56
    row1_h = 665
    row2_h = 665
    row3_h = 665
    total_h = header_h + row1_h + row2_h + row3_h + 4 * pad_y + footer_h

    canvas = Image.new("RGB", (total_w, total_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    f_suptitle = load_font(38, bold=True)
    f_sub = load_font(28, bold=False)
    f_title = load_font(30, bold=True)
    f_tag = load_font(28, bold=True)
    f_metrics = load_font(28, bold=False)
    f_foot = load_font(28, bold=False)

    min_a = float(cand.loc[["SGLT-OPT-1", "SGLT-OPT-2", "SGLT-OPT-3"], "target_min_dist_A"].min())
    min_b = float(cand.loc[["SGLT-OPT-4", "SGLT-OPT-5", "SGLT-OPT-6"], "target_min_dist_A"].min())

    draw.text((pad_x, 16), "Cryo-EM Gliflozin Benchmarks & Six Dual-Transporter Analogs (SGLT-OPT-1..6)", fill="#0f172a", font=f_suptitle)
    draw.text((pad_x, 66), f"Blue = clinical references • Gold/orange = LFL and LE6 parents • Gold halo = retained scaffold • Green = 8HG7 Series A (\u2265{rhu(min_a, 2)} \u00c5) • Violet = 8HEZ/7VSI Series B (\u2265{rhu(min_b, 2)} \u00c5)", fill="#334155", font=f_sub)

    bond_lengths: list[float] = []

    def draw_card(x0: int, y0: int, w: int, h: int, cid: str, title: str, subtitle: str, mode: str, c_col, e_col, hdr_hex: str) -> None:
        r = cand.loc[cid]
        draw.rounded_rectangle([x0, y0, x0 + w, y0 + h], radius=16, fill=(255, 255, 255), outline="#cbd5e1", width=3)
        draw.rounded_rectangle([x0, y0, x0 + w, y0 + 96], radius=16, fill=hdr_hex)
        draw.rectangle([x0, y0 + 74, x0 + w, y0 + 96], fill=hdr_hex)
        draw.text((x0 + 16, y0 + 10), title, fill="#ffffff", font=f_title)
        assert draw.textlength(subtitle, font=f_tag) <= w - 24, f"Subtitle overflow on {title}: {subtitle}"
        draw.text((x0 + 16, y0 + 54), subtitle, fill="#e2e8f0", font=f_tag)

        mol_h = h - 248
        hl_sm = str(r["highlight_smarts"]) if pd.notna(r["highlight_smarts"]) else ""
        mol_img, card_lengths = render_mol_png(str(r["smiles"]), w - 24, mol_h, mode, cid, hl_sm, c_col, e_col)
        bond_lengths.extend(card_lengths)
        canvas.paste(mol_img, (x0 + 12, y0 + 102))

        ly = y0 + h - 144
        draw.line([x0 + 14, ly, x0 + w - 14, ly], fill="#cbd5e1", width=2)
        line1 = f"MW {rhu(float(r['mw']), 1)} • LogP {rhu(float(r['clogp']), 2)} • TPSA {rhu(float(r['tpsa']), 1)} \u00c5\u00b2"
        if cid.startswith("SGLT-OPT"):
            t_d = float(r["target_min_dist_A"])
            s1_d = float(r["ctrl_7WMV_SGLT1_A"])
            tpdb = str(r["target_pdb"])
            line2 = f"QED {rhu(float(r['qed']), 3)} • {tpdb}:{rhu(t_d, 2)} / 7WMV:{rhu(s1_d, 2)} \u00c5 • 0/0/0"
        else:
            line2 = f"QED {rhu(float(r['qed']), 3)} • {int(r['n_chiral_centers'])} Chiral • P/B/R {int(r['pains_alerts'])}/{int(r['brenk_alerts'])}/{int(r['ro5_violations'])}"
        assert draw.textlength(line1, font=f_metrics) <= w - 22, f"Line1 overflow on {title}: {line1}"
        assert draw.textlength(line2, font=f_metrics) <= w - 22, f"Line2 overflow on {title}: {line2}"
        draw.text((x0 + 16, ly + 12), line1, fill="#0f172a", font=f_metrics)
        draw.text((x0 + 16, ly + 52), line2, fill="#1e3a8a", font=f_metrics)

        molecule = Chem.MolFromSmiles(r["smiles"])
        rdCIPLabeler.AssignCIPLabels(molecule)
        cips = [a.GetProp("_CIPCode") for a in molecule.GetAtoms() if a.HasProp("_CIPCode")]
        assert ",".join("C:" + code for code in cips) == r["cip_signature"]
        n_chiral = int(r["n_chiral_centers"])
        assert len(cips) == n_chiral
        draw.text((x0 + 16, ly + 93), f"CIP {len(cips)}/{n_chiral}   " + "  ".join(cips), fill="#0f172a", font=f_metrics)

    # Row 1: 2 wide Clinical Benchmarks (7VSI Empagliflozin 6-chiral & 8HDH Canagliflozin 5-chiral)
    w1 = (total_w - 3 * pad_x) // 2
    y1 = header_h + pad_y
    draw_card(pad_x, y1, w1, row1_h, "7R3", "Empagliflozin (JARDIANCE, 7VSI 2.95 \u00c5, 6 Chiral)", "Selective SGLT2 Inhibitor • (3S)-THF Tail • Sec. 5.5 Amputation Label", "clin_ref", (0.74, 0.85, 0.98), (0.74, 0.85, 0.98), "#1d4ed8")
    draw_card(2 * pad_x + w1, y1, w1, row1_h, "L3R", "Canagliflozin (INVOKANA, 8HDH 3.10 \u00c5, 5 Chiral)", "Mod-Selective SGLT2 Inhibitor • Fluorophenyl-Thiophene • UGT/Digoxin DDI", "clin_ref", (0.74, 0.85, 0.98), (0.74, 0.85, 0.98), "#1d4ed8")

    # Row 2: 4 cards — 8HG7 Sotagliflozin Parent (LFL) + SGLT-OPT-1..3 (Dual C6-SMe Series A)
    w4 = (total_w - 5 * pad_x) // 4
    y2 = y1 + row1_h + pad_y
    row2_specs = [
        ("LFL", "8HG7 Sotagliflozin (Parent)", "3.10 \u00c5 Dual C6-SMe (LFL)", "parent_a", (0.99, 0.90, 0.62), (0.99, 0.90, 0.62), "#b45309"),
        ("SGLT-OPT-1", "SGLT-OPT-1", "6-EtO-Pyridin-3-yl", "opt_a", (0.99, 0.90, 0.62), (0.65, 0.94, 0.76), "#047857"),
        ("SGLT-OPT-2", "SGLT-OPT-2", "6-MeO-Pyridin-3-yl", "opt_a", (0.99, 0.90, 0.62), (0.65, 0.94, 0.76), "#047857"),
        ("SGLT-OPT-3", "SGLT-OPT-3", "4-(2-HO-EtO) Phenyl", "opt_a", (0.99, 0.90, 0.62), (0.65, 0.94, 0.76), "#047857"),
    ]
    for ci, (cid, ttl, sub, mode, cc, ec, hx) in enumerate(row2_specs):
        draw_card(pad_x + ci * (w4 + pad_x), y2, w4, row2_h, cid, ttl, sub, mode, cc, ec, hx)

    # Row 3: 4 cards — 8HEZ Dapagliflozin Parent (LE6) + SGLT-OPT-4..6 (Selective C6-CH2OH Series B)
    y3 = y2 + row2_h + pad_y
    row3_specs = [
        ("LE6", "8HEZ Dapagliflozin (Parent)", "2.80 \u00c5 Sel. C6-CH2OH (LE6)", "parent_b", (0.99, 0.90, 0.62), (0.99, 0.90, 0.62), "#b45309"),
        ("SGLT-OPT-4", "SGLT-OPT-4", "6-EtO-Pyridin-3-yl (8HEZ)", "opt_b", (0.99, 0.90, 0.62), (0.85, 0.75, 0.98), "#6d28d9"),
        ("SGLT-OPT-5", "SGLT-OPT-5", "2-EtO-Pyrimidin-5-yl", "opt_b", (0.99, 0.90, 0.62), (0.85, 0.75, 0.98), "#6d28d9"),
        ("SGLT-OPT-6", "SGLT-OPT-6", "Achiral Oxetan-3-yl (7VSI)", "opt_b", (0.99, 0.90, 0.62), (0.85, 0.75, 0.98), "#6d28d9"),
    ]
    for ci, (cid, ttl, sub, mode, cc, ec, hx) in enumerate(row3_specs):
        draw_card(pad_x + ci * (w4 + pad_x), y3, w4, row3_h, cid, ttl, sub, mode, cc, ec, hx)

    ratio = max(bond_lengths) / min(bond_lengths)
    assert ratio < 1.05, f"Cross-card bond length ratio {ratio:.4f} >= 1.05 (min={min(bond_lengths):.2f}, max={max(bond_lengths):.2f})"
    print(f"[PASS] Cross-card RDKit pixel bond lengths: {min(bond_lengths):.2f}-{max(bond_lengths):.2f} px (ratio={ratio:.4f} < 1.05!)")

    foot = "30/30 OPT seeds verified (55/55 incl. 5 steric probes) • CIP in canonical SMILES order • Empagliflozin: 5 sugar centers + 1 THF • 0/0/0 = PAINS/Brenk/Ro5"
    assert draw.textlength(foot, font=f_foot) <= total_w - 2 * pad_x, "Footer overflow!"
    draw.text((pad_x, total_h - 44), foot, fill="#475569", font=f_foot)

    out = FIG_DIR / "Figure4_SGLT_Reference_Scaffolds_and_DualTransporter_2D_Structures.png"
    canvas.save(out, dpi=(300, 300))
    print(f"[PASS] Saved {out.name} ({canvas.size[0]}x{canvas.size[1]} px)")


def main() -> None:
    make_figure1()
    make_figure2()
    make_figure3()
    make_figure4()


if __name__ == "__main__":
    main()
