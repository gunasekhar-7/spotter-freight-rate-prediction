from pathlib import Path
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls
from docx.shared import Inches, Pt, RGBColor

OUT_DOCX = Path("reports/validation_and_modeling_report.docx")
DEC_CHART = Path("scorer_results/candidate_december.png")
QS_CHART = Path("reports/figures/02_quote_signal_regime_shift.png")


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
        r = p.add_run(h)
        r.bold = True
        r.font.size = Pt(9)
        r.font.color.rgb = RGBColor(255, 255, 255)
    for i, row in enumerate(rows):
        bg = "F4F8F9" if i % 2 == 1 else "FFFFFF"
        for j, val in enumerate(row):
            cell = table.rows[i + 1].cells[j]
            set_cell_bg(cell, bg)
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(2.5)
            p.paragraph_format.space_after = Pt(2.5)
            r = p.add_run(val)
            r.font.size = Pt(8.8)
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


def add_figure(doc: Document, img_path: Path, caption: str, width_in: float = 6.5) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(2)
    p.add_run().add_picture(str(img_path), width=Inches(width_in))

    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_after = Pt(8)
    r = cap.add_run(caption)
    r.italic = True
    r.font.size = Pt(8.8)
    r.font.color.rgb = RGBColor(69, 90, 96)


def main() -> None:
    if not DEC_CHART.is_file():
        raise FileNotFoundError(f"Missing {DEC_CHART}; run score.py first.")

    doc = Document()
    for sec in doc.sections:
        sec.top_margin = Inches(0.7)
        sec.bottom_margin = Inches(0.7)
        sec.left_margin = Inches(0.75)
        sec.right_margin = Inches(0.75)

    doc.styles["Normal"].font.name = "Calibri"
    doc.styles["Normal"].font.size = Pt(10)

    t = doc.add_paragraph()
    t.paragraph_format.space_after = Pt(2)
    rt = t.add_run("Freight Rate Prediction — Validation & Modeling Report")
    rt.bold = True
    rt.font.size = Pt(19)
    rt.font.color.rgb = RGBColor(6, 74, 86)

    sub = doc.add_paragraph()
    sub.paragraph_format.space_after = Pt(10)
    rs = sub.add_run("Spotter Machine Learning Engineer Assessment | Train/Validation Split, Data Forensics & December 2025 Curve")
    rs.font.size = Pt(10.5)
    rs.font.color.rgb = RGBColor(69, 90, 96)

    # 1. Validation & Split Approach
    add_heading(doc, "1. Train/Test Split & Validation Approach", level=1)
    p = doc.add_paragraph(
        "train_test.csv spans Jan 1 – Oct 31, 2025 (48,000 rows), whereas validation.csv spans Nov 1 – Dec 31, 2025 "
        "(12,000 rows) and introduces 8 unseen cities and 736 unseen lanes. Random K-fold CV leaks same-day/same-week "
        "macro market_index regimes and overstates generalization. We therefore designed a three-part validation suite "
        "where all medians, outlier cutoffs, scalers, and models fit strictly on each training slice:"
    )
    p.paragraph_format.space_after = Pt(4)
    add_bullet(doc, "Primary 2-Month Out-of-Time Holdout (Jan–Aug → Sep–Oct): ", "Evaluates 9,523 strictly future rows, mirroring the exact 2-month Nov–Dec forecast horizon.")
    add_bullet(doc, "Expanding Monthly Folds (Aug, Sep, Oct): ", "Tests stability month-by-month; this caught a critical tree-clamping failure where allowing Stage-2 trees to split on raw days caused October Clean MAE to spike from $33.22 to $77.45.")
    add_bullet(doc, "8-City Spatial Cold-Start Holdout (n = 12,562): ", "Holds out 8 entire cities from training to match the 8 unseen validation cities and verify continuous geospatial features.")
    add_bullet(doc, "Honest 10-Month Blind Spot: ", "Because labeled history ends Oct 31, local CV cannot directly observe US Thanksgiving or Christmas holiday surges; we avoid inventing unsupported holiday spikes and rely on conservative linear trend + weekly seasonality + market_index.")

    # 2. Data Quality Findings
    add_heading(doc, "2. Key Data-Quality Catches & Preprocessing", level=1)
    add_table(
        doc,
        ["Data Issue", "Observed Impact", "Applied Fix & Verified Effect"],
        [
            ["quote_signal regime shift", "Flips +0.49 → -0.47 → noise (Aug/Nov/Dec)", "Dropped feature; August holdout Clean MAE improved $112.76 → $37.98."],
            ["Negative weight sign-flips", "0.61% train / 1.21% val (-47.5k to -5k lb)", "Added weight_was_negative + weight_missing flags; abs(weight) + train median."],
            ["Missing market_index", "0.78% train / 2.08% val nulls (within-day std ≈ 0.025)", "Imputed using same-date median market_index (fallback to train median)."],
            ["~1.4% corrupted targets", "675 train rows < $1.20/mi or > $3.60/mi (up to $25,533)", "Filtered [1.2, 3.6] in Stage-1 training + L1 loss in Stage 2; evaluated on both Raw & Clean MAE."],
            ["8 unseen cities & 70-mi floor", "736 unseen val lanes; short hauls clamped at 70 mi", "Used continuous Haversine, capped circuity [1.0, 2.5], bearing sin/cos, and coordinates."],
        ],
    )
    if QS_CHART.is_file():
        add_figure(
            doc,
            QS_CHART,
            "Figure 1: Monthly quote_signal regime flips in training and collapse into uncorrelated noise in August and Nov–Dec validation.",
            width_in=6.2,
        )

    # 3. Model Selection & Benchmark Results
    add_heading(doc, "3. Model Selection & Validation Results", level=1)
    p2 = doc.add_paragraph(
        "We predict rate-per-mile (rpm = posted_rate / distance) weighted by distance under L1/absolute loss so training "
        "error aligns with dollar MAE. Standard tree ensembles cannot extrapolate linear time trends past Oct 31, while a "
        "pure linear model misses non-linear lane and equipment interactions. Option C combines Stage-1 Ridge(alpha=50.0) "
        "(linear days trend, market_index, 1/distance, and day-of-week sin/cos) with Stage-2 HistGradientBoostingRegressor "
        "(loss='absolute_error', excluding days so trees never clamp to late-September spikes)."
    )
    p2.paragraph_format.space_after = Pt(4)

    add_table(
        doc,
        ["Model (Sep–Oct 2-Month Holdout)", "Raw MAE", "Clean MAE", "Median AE", "Clean rpm R2"],
        [
            ["Option A: Ridge baseline (weighted, clean train)", "$114.93", "$59.11", "$40.09", "0.9200"],
            ["Option B: Standalone HistGB (L1 loss)", "$116.90", "$61.17", "$41.09", "0.9202"],
            ["Option C: Ridge Stage 1 + HistGB L1 Resid (no days in S2)", "$108.55", "$52.69", "$35.10", "0.9381"],
        ],
    )
    add_table(
        doc,
        ["Additional Validation Check (Clean MAE)", "Option A (Ridge)", "Option C (Hybrid)", "Key Takeaway"],
        [
            ["Expanding Fold: Aug (Train Jan–Jul)", "$45.35", "$35.12", "Hybrid cuts error by $10.23."],
            ["Expanding Fold: Sep (Train Jan–Aug)", "$70.42", "$64.82", "Captures non-linear Q3 residuals."],
            ["Expanding Fold: Oct (Train Jan–Sep)", "$44.11", "$33.22", "Dropping days from S2 avoids $77.45 spike."],
            ["8-City Spatial Cold-Start (n = 12,562)", "$48.94", "$40.79", "Geospatial features generalize cleanly."],
        ],
    )

    # 4. Fixed December 2025 Prediction Chart
    add_heading(doc, "4. Fixed December 2025 Prediction Chart", level=1)
    p3 = doc.add_paragraph(
        "december_chart_inputs.csv holds route and load inputs constant (Lexington → Fort Wayne, 360 miles, Dry Van, "
        "32,000 lb) across Dec 1–31, 2025 while omitting coordinates and market_index. We looked up exact Lexington "
        "(36.99152, -84.99876) and Fort Wayne (41.31561, -85.36206) coordinates from train_test.csv and compared two ways "
        "of supplying daily market_index: Path A (pure calendar-projected from Jan–Oct: $834.14–$849.28, mean $840.61) and "
        "Path B (batch daily median from validation.csv: $831.88–$854.11, mean $843.00). Both agree within $2.40/load on "
        "average. Path B was used for the final chart below (with causal trailing rolling medians recommended for live API serving)."
    )
    p3.paragraph_format.space_after = Pt(4)
    add_figure(
        doc,
        DEC_CHART,
        "Figure 2: Fixed December 2025 predicted rate curve generated by score.py (smooth Wed–Thu peaks and gentle year-end rise).",
        width_in=6.5,
    )

    OUT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT_DOCX)
    print(f"Saved final report: {OUT_DOCX}")


if __name__ == "__main__":
    main()
