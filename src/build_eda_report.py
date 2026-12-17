from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

TEAL = "#064A56"
MINT = "#2A9D8F"
CORAL = "#D95F43"
AMBER = "#E09F3E"
SLATE = "#455A60"
GRID = "#DCE4E6"

FIG_DIR = Path("reports/figures")
OUT_DOCX = Path("reports/eda_summary_report.docx")


def style_ax(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#9DAFB3")
    ax.grid(axis="y", color=GRID, linewidth=0.7, alpha=0.8)
    ax.set_axisbelow(True)


def make_charts(tr: pd.DataFrame, va: pd.DataFrame) -> dict[str, Path]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    paths = {}

    # 1. Missingness & Weight Cleaning
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=180)
    cats = ["weight nulls", "weight < 0\n(sign-flip)", "market_index\nnulls"]
    tr_pcts = [
        tr["weight"].isna().mean() * 100,
        (tr["weight"] <= 0).mean() * 100,
        tr["market_index"].isna().mean() * 100,
    ]
    va_pcts = [
        va["weight"].isna().mean() * 100,
        (va["weight"] <= 0).mean() * 100,
        va["market_index"].isna().mean() * 100,
    ]
    x = np.arange(len(cats))
    w = 0.36
    b1 = ax1.bar(x - w / 2, tr_pcts, w, label="Train (Jan–Oct)", color=TEAL)
    b2 = ax1.bar(x + w / 2, va_pcts, w, label="Validation (Nov–Dec)", color=CORAL)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.05, f"{h:.2f}%", ha="center", va="bottom", fontsize=8.5)
    ax1.set_xticks(x, cats)
    ax1.set_ylabel("Share of rows (%)")
    ax1.set_ylim(0, max(va_pcts) * 1.25)
    ax1.set_title("Anomaly Rates Double in Validation", loc="left", fontweight="bold", fontsize=11)
    ax1.legend(frameon=False, fontsize=9)
    style_ax(ax1)

    w_raw = tr["weight"].dropna()
    w_clean = tr["weight"].abs().fillna(tr["weight"].abs().median())
    bins = np.linspace(-50000, 50000, 41)
    ax2.hist(w_raw, bins=bins, alpha=0.55, color=CORAL, label="Raw weight (with sign flips)", density=True)
    ax2.hist(w_clean, bins=bins, alpha=0.65, color=TEAL, label="Cleaned: abs(weight) + median", density=True)
    ax2.axvline(0, color="#333333", linestyle="--", linewidth=0.9)
    ax2.set_xlabel("Weight (lb)")
    ax2.set_ylabel("Density")
    ax2.set_title("Weight Distribution Before vs. After Cleaning", loc="left", fontweight="bold", fontsize=11)
    ax2.legend(frameon=False, fontsize=8.5, loc="upper left")
    style_ax(ax2)

    fig.tight_layout()
    p1 = FIG_DIR / "01_missingness_and_weight_cleaning.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    paths["missing_weight"] = p1

    # 2. quote_signal Regime Flip & Noise Collapse
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=180)
    tr_m = tr.groupby(tr["date_dt"].dt.month)
    months_tr = sorted(tr_m.groups.keys())
    corrs = [tr_m.get_group(m)["quote_signal"].corr(tr_m.get_group(m)["rpm"]) for m in months_tr]
    bar_colors = [MINT if c > 0.2 else (CORAL if c < -0.2 else SLATE) for c in corrs]
    ax1.bar(months_tr, corrs, color=bar_colors, width=0.65)
    ax1.axhline(0, color="#333333", linewidth=0.9)
    for m, c in zip(months_tr, corrs):
        offset = 0.03 if c >= 0 else -0.06
        ax1.text(m, c + offset, f"{c:+.2f}", ha="center", fontsize=8)
    ax1.set_xticks(months_tr, [f"M{m:02d}" for m in months_tr])
    ax1.set_ylim(-0.65, 0.65)
    ax1.set_ylabel("Pearson r(quote_signal, rpm)")
    ax1.set_title("quote_signal Flips Sign & Collapses in Aug", loc="left", fontweight="bold", fontsize=11)
    style_ax(ax1)

    all_df = pd.concat(
        [
            tr.assign(split="Train")[["date_dt", "quote_signal", "distance", "split"]],
            va.assign(split="Val")[["date_dt", "quote_signal", "distance", "split"]],
        ]
    )
    all_df["m"] = all_df["date_dt"].dt.month
    m_all = list(range(1, 13))
    c_dist = [all_df[all_df["m"] == m]["quote_signal"].corr(all_df[all_df["m"] == m]["distance"]) for m in m_all]
    c_colors = [TEAL if m <= 10 else AMBER for m in m_all]
    ax2.bar(m_all, c_dist, color=c_colors, width=0.65)
    ax2.axhline(0, color="#333333", linewidth=0.9)
    ax2.set_xticks(m_all, [f"M{m:02d}" for m in m_all], fontsize=8.5)
    ax2.set_ylim(-0.85, 0.85)
    ax2.set_ylabel("Pearson r(quote_signal, distance)")
    ax2.set_title("Nov–Dec Matches August's Uncorrelated Noise", loc="left", fontweight="bold", fontsize=11)
    ax2.text(10.6, 0.12, "Val (M11–M12)\nr ≈ 0.01", fontsize=8.5, color="#8A5A00", fontweight="bold")
    style_ax(ax2)

    fig.tight_layout()
    p2 = FIG_DIR / "02_quote_signal_regime_shift.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    paths["quote_signal"] = p2

    # 3. Rate Drivers (RPM vs Distance Outliers + Equipment)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=180)
    samp = tr.sample(n=4500, random_state=42)
    clean_mask = samp["rpm"].between(1.2, 3.6)
    ax1.scatter(samp.loc[clean_mask, "distance"], samp.loc[clean_mask, "rpm"], s=7, alpha=0.35, color=TEAL, label="Clean loads (~98.6%)")
    out_all = tr[~tr["rpm"].between(1.2, 3.6)]
    ax1.scatter(out_all["distance"], out_all["rpm"], s=10, alpha=0.6, color=CORAL, label=f"Corrupted targets ({len(out_all)} rows, 1.4%)")
    ax1.set_xlabel("Distance (miles)")
    ax1.set_ylabel("Rate per mile ($/mi)")
    ax1.set_title("Short-Haul Hyperbolic Curve & Target Outliers", loc="left", fontweight="bold", fontsize=11)
    ax1.legend(frameon=False, fontsize=8.5, loc="upper right")
    style_ax(ax1)

    eq_order = ["Dry Van", "Flatbed", "Reefer"]
    clean_tr = tr[tr["rpm"].between(1.2, 3.6)]
    box_data = [clean_tr.loc[clean_tr["equipment"] == eq, "rpm"].values for eq in eq_order]
    bp = ax2.boxplot(box_data, tick_labels=eq_order, patch_artist=True, showfliers=False, medianprops=dict(color="white", linewidth=1.8))
    for patch, c in zip(bp["boxes"], [TEAL, MINT, AMBER]):
        patch.set_facecolor(c)
        patch.set_alpha(0.88)
    medians = [np.median(d) for d in box_data]
    for i, med in enumerate(medians, start=1):
        ax2.text(i, med + 0.03, f"${med:.2f}", ha="center", va="bottom", fontsize=8.5, color="white", fontweight="bold")
    ax2.set_ylabel("Clean Rate per mile ($/mi)")
    ax2.set_title("RPM Hierarchy by Equipment (Clean Loads)", loc="left", fontweight="bold", fontsize=11)
    style_ax(ax2)

    fig.tight_layout()
    p3 = FIG_DIR / "03_rate_drivers_and_outliers.png"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    paths["drivers_outliers"] = p3

    # 4. Monthly & Weekly Seasonality
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=180)
    m_rpm = clean_tr.groupby(clean_tr["date_dt"].dt.month)["rpm"].mean()
    m_mkt_tr = tr.groupby(tr["date_dt"].dt.month)["market_index"].mean()
    m_mkt_va = va.groupby(va["date_dt"].dt.month)["market_index"].mean()

    l1 = ax1.plot(m_rpm.index, m_rpm.values, marker="o", color=TEAL, linewidth=2.3, label="Clean Mean RPM ($/mi)")
    ax1.set_xticks(range(1, 13), [f"M{m:02d}" for m in range(1, 13)], fontsize=8.5)
    ax1.set_ylabel("Mean RPM ($/mi)", color=TEAL)
    ax1.tick_params(axis="y", labelcolor=TEAL)
    ax1.set_ylim(1.95, 2.40)
    ax1.set_title("Monthly RPM & Market Index Shift (Jan–Dec)", loc="left", fontweight="bold", fontsize=11)
    style_ax(ax1)

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    l2 = ax1_r.plot(m_mkt_tr.index, m_mkt_tr.values, marker="s", linestyle="--", color=CORAL, linewidth=2.0, label="Train market_index")
    l3 = ax1_r.plot(m_mkt_va.index, m_mkt_va.values, marker="s", linestyle="--", color=AMBER, linewidth=2.0, label="Val market_index")
    ax1_r.set_ylabel("Mean market_index", color=CORAL)
    ax1_r.tick_params(axis="y", labelcolor=CORAL)
    ax1_r.set_ylim(0.80, 1.40)
    lines = l1 + l2 + l3
    ax1.legend(lines, [l.get_label() for l in lines], frameon=False, fontsize=8, loc="upper right")

    dow_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    dv = clean_tr[clean_tr["equipment"] == "Dry Van"]
    dow_rpm = dv.groupby(dv["date_dt"].dt.dayofweek)["rpm"].mean()
    dow_mkt = dv.groupby(dv["date_dt"].dt.dayofweek)["market_index"].mean()

    d1 = ax2.plot(range(7), dow_rpm.values, marker="o", color=TEAL, linewidth=2.3, label="Dry Van Mean RPM ($/mi)")
    ax2.set_xticks(range(7), dow_names)
    ax2.set_ylabel("Mean RPM ($/mi)", color=TEAL)
    ax2.tick_params(axis="y", labelcolor=TEAL)
    ax2.set_ylim(2.055, 2.118)
    ax2.set_title("Weekly Pricing Cycle (Wed–Thu Peak)", loc="left", fontweight="bold", fontsize=11)
    style_ax(ax2)

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    d2 = ax2_r.plot(range(7), dow_mkt.values, marker="s", linestyle="--", color=MINT, linewidth=2.0, label="Mean market_index")
    ax2_r.set_ylabel("Mean market_index", color=MINT)
    ax2_r.tick_params(axis="y", labelcolor=MINT)
    ax2_r.set_ylim(0.97, 1.215)
    d_lines = d1 + d2
    ax2.legend(d_lines, [l.get_label() for l in d_lines], frameon=False, fontsize=8, loc="upper right")

    fig.tight_layout()
    p4 = FIG_DIR / "04_temporal_and_weekly_seasonality.png"
    fig.savefig(p4, bbox_inches="tight")
    plt.close(fig)
    paths["seasonality"] = p4
    return paths


def set_cell_bg(cell, hex_color: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def add_table(doc: Document, headers: list[str], rows: list[list[str]]) -> None:
    table = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, h in enumerate(headers):
        cell = table.rows[0].cells[j]
        set_cell_bg(cell, "064A56")
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(3)
        p.paragraph_format.space_after = Pt(3)
        run = p.add_run(h)
        run.bold = True
        run.font.size = Pt(9)
        run.font.color.rgb = RGBColor(255, 255, 255)
    for i, row in enumerate(rows):
        bg = "F4F8F9" if i % 2 == 1 else "FFFFFF"
        for j, val in enumerate(row):
            cell = table.rows[i + 1].cells[j]
            set_cell_bg(cell, bg)
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(2.5)
            p.paragraph_format.space_after = Pt(2.5)
            run = p.add_run(val)
            run.font.size = Pt(8.8)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def add_heading(doc: Document, text: str, level: int = 1) -> None:
    h = doc.add_heading(text, level=level)
    for r in h.runs:
        r.font.color.rgb = RGBColor(6, 74, 86) if level == 1 else RGBColor(36, 79, 88)


def add_bullet(doc: Document, lead: str, body: str) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(3)
    r1 = p.add_run(lead)
    r1.bold = True
    r1.font.size = Pt(10)
    r2 = p.add_run(body)
    r2.font.size = Pt(10)


def add_figure(doc: Document, img_path: Path, caption: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(2)
    p.add_run().add_picture(str(img_path), width=Inches(6.4))

    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_after = Pt(8)
    r = cap.add_run(caption)
    r.italic = True
    r.font.size = Pt(8.8)
    r.font.color.rgb = RGBColor(69, 90, 96)


def build_docx(paths: dict[str, Path]) -> None:
    doc = Document()
    for sec in doc.sections:
        sec.top_margin = Inches(0.7)
        sec.bottom_margin = Inches(0.7)
        sec.left_margin = Inches(0.75)
        sec.right_margin = Inches(0.75)

    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(10)

    # Title
    t = doc.add_paragraph()
    t.paragraph_format.space_after = Pt(2)
    rt = t.add_run("Exploratory Data Analysis (EDA) Summary Report")
    rt.bold = True
    rt.font.size = Pt(20)
    rt.font.color.rgb = RGBColor(6, 74, 86)

    sub = doc.add_paragraph()
    sub.paragraph_format.space_after = Pt(10)
    rs = sub.add_run("Spotter Machine Learning Engineer Assessment — US Truckload Freight Rate Prediction")
    rs.font.size = Pt(11)
    rs.font.color.rgb = RGBColor(69, 90, 96)

    # 1. Dataset Overview
    add_heading(doc, "1. Dataset Overview & Initial Audit", level=1)
    p = doc.add_paragraph(
        "This report evaluates data quality, missingness drift, feature stability, and pricing drivers across "
        "Spotter's US truckload freight dataset prior to model training. Modeling rate-per-mile (rpm = posted_rate / distance) "
        "stabilizes variance across haul lengths and guarantees strictly positive dollar predictions."
    )
    p.paragraph_format.space_after = Pt(6)

    add_table(
        doc,
        ["File", "Rows", "Date Range", "Schema & Structural Notes"],
        [
            ["data/train_test.csv", "48,000", "2025-01-01 to 2025-10-31", "Labeled dev set: load_id, 12 features, posted_rate ($57.22–$25,533.00)."],
            ["data/validation.csv", "12,000", "2025-11-01 to 2025-12-31", "Out-of-time test set (no target). Higher volume (197 vs. 157 med loads/day)."],
            ["data/december_chart_inputs.csv", "31", "2025-12-01 to 2025-12-31", "Fixed lane (Lexington → Fort Wayne, 360 mi, Dry Van, 32,000 lb); 6 features only."],
        ],
    )
    add_bullet(doc, "Zero duplicates & continuous calendar: ", "0 duplicate load_id or feature rows; 0 missing days in Jan–Oct or Nov–Dec.")
    add_bullet(doc, "Stable equipment mix: ", "Dry Van (~56.7%), Reefer (~25.2%), and Flatbed (~18.1%) match closely across train and validation.")

    # 2. Missing Data Analysis
    add_heading(doc, "2. Missing Data Analysis & Imputation Strategy", level=1)
    p = doc.add_paragraph(
        "Only weight and market_index contain missing values, and both null rates and negative-weight errors more than "
        "double in the Nov–Dec validation period—confirming covariate shift between training and inference."
    )
    p.paragraph_format.space_after = Pt(6)

    add_table(
        doc,
        ["Feature", "Train Nulls", "Val Nulls", "Imputation & Cleaning Strategy"],
        [
            ["weight", "300 (0.62%)", "165 (1.38%)", "Add weight_missing & weight_was_negative flags, apply abs(weight), impute with train median (31,496 lb)."],
            ["market_index", "374 (0.78%)", "249 (2.08%)", "Impute using same-date median market_index (within-day std ≈ 0.025); fallback to train median."],
        ],
    )
    add_table(
        doc,
        ["Dataset & Feature", "Non-Null (Before → After)", "Median (Before → After)", "Mean (Before → After)", "Std Dev (Before → After)"],
        [
            ["Train weight (lb)", "47,700 → 48,000", "31,436.5 → 31,496.0", "31,028.8 → 31,417.7", "9,391.4 → 7,971.5"],
            ["Val weight (lb)", "11,835 → 12,000", "31,193.0 → 31,477.5", "30,506.6 → 31,285.9", "10,572.6 → 7,932.9"],
            ["Train market_index", "47,626 → 48,000", "1.05580 → 1.05580", "1.08339 → 1.08336", "0.16809 → 0.16803"],
            ["Val market_index", "11,751 → 12,000", "0.92290 → 0.92250", "0.92691 → 0.92689", "0.07411 → 0.07402"],
        ],
    )
    add_figure(
        doc,
        paths["missing_weight"],
        "Figure 1: Missingness and weight polarity errors double in validation (left); abs(weight) + median imputation restores clean distribution (right).",
    )

    # 3. Unexpected Anomalies
    add_heading(doc, "3. Unexpected Anomalies & Data Quality Issues", level=1)
    add_bullet(
        doc,
        "quote_signal regime switching & noise collapse: ",
        "Correlates +0.45 to +0.49 with rpm in Jan–Mar/Jun/Sep, flips to -0.43 to -0.47 in Apr/May/Jul/Oct (quote_signal + rpm ≈ 4.15), "
        "and turns into uncorrelated noise in Aug (r = -0.014) and validation Nov–Dec (r_distance ≈ 0.01). Will verify exclusion via an August holdout ablation.",
    )
    add_bullet(
        doc,
        "Sign-flipped weights (ETL polarity bug): ",
        "292 train rows (0.61%) and 145 validation rows (1.21%) carry negative weights (-47,500 to -5,000 lb) mirroring valid loads.",
    )
    add_bullet(
        doc,
        "Corrupted target outliers (~1.4% of train): ",
        "679 train rows (337 < $1.20/mi; 342 > $3.60/mi, up to $14.13/mi) occur uniformly across months. Handle inside training folds via robust L1/Huber loss while reporting both Raw and Clean holdout MAE.",
    )
    add_bullet(
        doc,
        "8 unseen cities & 736 unseen lanes in validation: ",
        "Allentown, Charlotte, Chicago, Jackson, Knoxville, Laredo, Norfolk, and San Diego never appear in training, while every city has a unique (lat, lon) pair—requiring continuous geospatial features.",
    )
    add_bullet(
        doc,
        "Short-haul 70-mile floor: ",
        "22 train and 16 validation short-haul records clamp distance at 70.0 miles (highway circuity median is 1.182x Haversine).",
    )
    add_figure(
        doc,
        paths["quote_signal"],
        "Figure 2: Monthly quote_signal regime shifts in training (left) and validation Nov–Dec matching August's uncorrelated noise (right).",
    )
    add_figure(
        doc,
        paths["drivers_outliers"],
        "Figure 3: Hyperbolic RPM decay with distance plus 1.4% corrupted target outliers (left) and clean RPM tiers across equipment types (right).",
    )

    # 4. Key Findings & Rate Drivers
    add_heading(doc, "4. Key Findings & Rate Drivers", level=1)
    p = doc.add_paragraph(
        "Controlling for Dry Van equipment and medium hauls (800–1,200 miles, clean rpm in [1.4, 3.0]) isolates the true pricing physics:"
    )
    p.paragraph_format.space_after = Pt(4)
    add_table(
        doc,
        ["Pricing Driver", "Observed Signal (Controlled / Clean Slice)", "Modeling Implication"],
        [
            ["distance & 1/distance", "r(dist, posted_rate) = +0.909; r(dist, rpm) = -0.273", "Include 1/distance to linearize fixed pickup/delivery overhead on short hauls."],
            ["market_index", "r(market_index, rpm) = +0.466; Fall drops to 0.89–0.93", "Keep in linear/multiplicative Stage-1 term so trees do not clamp below training min."],
            ["weight", "r(weight, rpm) = +0.386", "Apply abs(weight) + median imputation + sign-flip/missingness flags."],
            ["equipment", "Median RPM: Dry Van $2.05 < Flatbed $2.22 < Reefer $2.31", "Allow interactions with distance, region, and seasonality."],
            ["Geography (lat, lon)", "r = -0.27 to -0.28 across coordinates", "Use Haversine, circuity, cyclical bearing (sin/cos), and rotated coords for unseen cities."],
            ["Calendar rhythm", "Clean RPM peaks Jun ($2.30) & Wed–Thu ($2.10–$2.11 Dry Van); +0.52 linear drift", "Encode linear days trend + smooth day-of-week sin/cos (avoiding annual doy bend)."],
        ],
    )
    add_figure(
        doc,
        paths["seasonality"],
        "Figure 4: Monthly clean RPM vs. market_index shift into Nov–Dec (left) and recurring Wed–Thu weekly pricing peak (right).",
    )

    # 5. Modeling Readiness & Next Steps
    add_heading(doc, "5. Modeling Readiness & Next Steps", level=1)
    add_bullet(
        doc,
        "Out-of-time & spatial CV: ",
        "Primary holdout Jan–Aug → Sep–Oct (matching the 2-month Nov–Dec forecast horizon), expanding monthly folds (Aug/Sep/Oct), plus an 8-city spatial Group Holdout. Explicitly note that Oct 31 history cannot observe Thanksgiving/Christmas surges.",
    )
    add_bullet(
        doc,
        "Option A baseline → Option C hybrid: ",
        "Benchmark Option A (Ridge on rpm with linear days + dow_sin/cos) first, then upgrade to Option C (Stage-1 Ridge + Stage-2 HistGB L1 residuals without days in Stage 2 so trees cannot clamp onto late-month spikes); verify sample weighting empirically on CV.",
    )
    add_bullet(
        doc,
        "December 6-feature bridge: ",
        "Look up exact Lexington (36.99152, -84.99876) and Fort Wayne (41.31561, -85.36206) coordinates from train_test.csv, and compare Path A (calendar-forecasted market_index) vs. Path B (validation.csv daily median) side-by-side.",
    )

    OUT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT_DOCX)
    print(f"Saved Word report: {OUT_DOCX}")


def main() -> None:
    tr = pd.read_csv("data/train_test.csv")
    va = pd.read_csv("data/validation.csv")
    tr["date_dt"] = pd.to_datetime(tr["date"])
    va["date_dt"] = pd.to_datetime(va["date"])
    tr["rpm"] = tr["posted_rate"] / tr["distance"]
    paths = make_charts(tr, va)
    build_docx(paths)


if __name__ == "__main__":
    main()
