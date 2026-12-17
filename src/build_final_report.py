import base64
import shutil
import subprocess
import tempfile
from pathlib import Path
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls
from docx.shared import Inches, Pt, RGBColor

OUT_DOCX = Path("reports/validation_and_modeling_report.docx")
OUT_PDF = Path("reports/validation_and_modeling_report.pdf")
DEC_CHART = Path("scorer_results/candidate_december.png")
QS_CHART = Path("reports/figures/02_quote_signal_regime_shift.png")
PATH_CHART = Path("reports/figures/05_december_path_a_vs_b.png")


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
    for req in (DEC_CHART, PATH_CHART):
        if not req.is_file():
            raise FileNotFoundError(f"Missing {req}; run train.py and score.py first.")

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
        "macro market_index regimes and overstates generalization. We designed a three-part validation suite where "
        "all medians, outlier cutoffs, scalers, and models fit strictly inside each training slice:"
    )
    p.paragraph_format.space_after = Pt(4)
    add_bullet(doc, "Primary 2-Month Out-of-Time Holdout (Jan–Aug → Sep–Oct): ", "Evaluates 9,523 strictly future rows, mirroring the exact 2-month Nov–Dec forecast horizon.")
    add_bullet(doc, "Expanding Monthly Folds (Aug, Sep, Oct): ", "Tests stability month-by-month; this caught a critical tree-clamping failure where allowing Stage-2 trees to split on raw days caused October Clean MAE to spike from $33.24 to $77.45.")
    add_bullet(doc, "8-City Spatial Cold-Start Holdout (n = 12,562): ", "Holds out 8 entire cities from training to mirror the 8 unseen validation cities and verify continuous geospatial features.")
    add_bullet(doc, "Honest 10-Month Blind Spot: ", "Because labeled history ends Oct 31, local CV cannot directly observe US Thanksgiving or Christmas surges; we avoid inventing unsupported holiday spikes and rely on conservative linear trend + weekly seasonality + market_index.")

    # 2. Data Quality Findings
    add_heading(doc, "2. Key Data-Quality Catches & Preprocessing", level=1)
    add_table(
        doc,
        ["Data Issue", "Observed Impact", "Applied Fix & Empirical Verification"],
        [
            ["quote_signal regime shift", "Flips +0.49 → -0.47 → noise (Aug/Nov/Dec)", "Dropped feature. 3-arm Aug ablation: Dropped $37.98 vs. Raw $112.76 vs. Regime-aligned $242.71 Clean MAE."],
            ["Negative weight sign-flips", "0.61% train / 1.21% val (-47.5k to -5k lb)", "Added weight_was_negative + weight_missing flags; abs(weight) + train median (31,496 lb)."],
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
    add_heading(doc, "3. Model Selection & Benchmark Results", level=1)
    p2 = doc.add_paragraph(
        "We predict rate-per-mile (rpm = posted_rate / distance) and reconstruct dollar rates as predicted_rpm × distance. "
        "Standard tree ensembles cannot extrapolate linear time trends past Oct 31, while a pure linear model misses non-linear "
        "lane and equipment interactions. Our winning Option C combines Stage-1 Ridge(alpha=50.0) (linear days trend, "
        "market_index, 1/distance, and day-of-week sin/cos; avoiding annual doy harmonics that bent Sep–Oct downward after June) "
        "with Stage-2 HistGradientBoostingRegressor (loss='absolute_error', excluding days so trees cannot clamp onto late-September surges). "
        "Empirical CV also showed unweighted rpm training ($49.86 Clean MAE) outperformed distance-weighted training ($52.69) "
        "and market_index-normalized targets ($65.60) because 30x upweighting on 3,000-mile hauls starved tree splits on shorter loads."
    )
    p2.paragraph_format.space_after = Pt(4)

    add_table(
        doc,
        ["Model / Ablation (Sep–Oct 2-Month Holdout)", "Raw MAE", "Clean MAE", "Median AE", "Clean rpm R2"],
        [
            ["Option A: Ridge baseline (weighted, clean train)", "$114.93", "$59.11", "$40.09", "0.9200"],
            ["Option A: Ridge baseline (unweighted, clean train)", "$114.69", "$58.88", "$39.69", "0.9247"],
            ["Option A: Ridge baseline (log_rpm, weighted)", "$114.58", "$58.76", "$40.79", "0.9196"],
            ["Option B: Standalone HistGB (L1 loss, weighted)", "$116.90", "$61.17", "$41.09", "0.9202"],
            ["Option C: Hybrid (distance-weighted)", "$108.55", "$52.69", "$35.10", "0.9381"],
            ["Option C: Hybrid (rpm / market_index normalized)", "$121.27", "$65.60", "$46.07", "0.8988"],
            ["Option C: Hybrid (unweighted, no days in S2) [Selected]", "$105.76", "$49.86", "$32.84", "0.9443"],
        ],
    )
    add_table(
        doc,
        ["Additional Validation Check (Clean MAE)", "Option A (Ridge)", "Option C (Unweighted)", "Key Takeaway"],
        [
            ["Expanding Fold: Aug (Train Jan–Jul)", "$45.35", "$36.22", "Hybrid cuts error by $9.13."],
            ["Expanding Fold: Sep (Train Jan–Aug)", "$70.42", "$61.57", "Captures non-linear Q3 residuals."],
            ["Expanding Fold: Oct (Train Jan–Sep)", "$44.11", "$33.24", "Dropping days from S2 avoids $77.45 spike."],
            ["8-City Spatial Cold-Start (n = 12,562)", "$48.94", "$40.71", "Geospatial features generalize cleanly."],
        ],
    )

    # 4. Fixed December 2025 Prediction Chart
    add_heading(doc, "4. Fixed December 2025 Prediction Chart", level=1)
    p3 = doc.add_paragraph(
        "december_chart_inputs.csv holds route and load inputs constant (Lexington → Fort Wayne, 360 miles, Dry Van, "
        "32,000 lb) across Dec 1–31, 2025 while omitting coordinates and market_index. We looked up exact Lexington "
        "(36.99152, -84.99876) and Fort Wayne (41.31561, -85.36206) coordinates from train_test.csv and compared two ways "
        "of supplying daily market_index: Path A (strictly out-of-sample calendar projection from Jan–Oct) vs. Path B "
        "(transductive batch daily median from validation.csv, valid since targets are absent). Both agree closely in level "
        "and slope; Path B drives the final chart below (with causal trailing rolling medians recommended for live API serving)."
    )
    p3.paragraph_format.space_after = Pt(4)
    add_figure(
        doc,
        DEC_CHART,
        "Figure 2: Fixed December 2025 predicted rate curve generated by score.py (smooth Wed–Thu peaks and gentle year-end rise).",
        width_in=6.5,
    )
    add_figure(
        doc,
        PATH_CHART,
        "Figure 3: Side-by-side comparison of Path B (validation daily median market_index) vs. Path A (train-only calendar projection).",
        width_in=6.3,
    )

    OUT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT_DOCX)
    print(f"Saved final DOCX report: {OUT_DOCX}")
    build_pdf()


def _img_b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def build_pdf() -> None:
    browser = next(
        (
            p
            for p in [
                r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                r"C:\Program Files\Google\Chrome\Application\chrome.exe",
                shutil.which("msedge"),
                shutil.which("chrome"),
            ]
            if p and Path(p).is_file()
        ),
        None,
    )
    if not browser:
        print("Skipped PDF export: Edge/Chrome not found (DOCX saved).")
        return

    html = f"""<!doctype html>
<html>
<head>
<meta charset="utf-8">
<style>
  @page {{ size: letter; margin: 0.55in 0.65in; }}
  body {{ font-family: "Segoe UI", Calibri, Arial, sans-serif; color: #1E2B2E; font-size: 9.6pt; line-height: 1.42; margin: 0; }}
  h1 {{ color: #064A56; font-size: 18pt; margin: 0 0 2px 0; }}
  .sub {{ color: #455A60; font-size: 9.8pt; margin: 0 0 12px 0; padding-bottom: 8px; border-bottom: 2px solid #064A56; }}
  h2 {{ color: #064A56; font-size: 11.8pt; margin: 14px 0 5px 0; break-after: avoid; }}
  p {{ margin: 0 0 7px 0; }}
  ul {{ margin: 3px 0 8px 18px; padding: 0; }}
  li {{ margin-bottom: 3px; }}
  table {{ width: 100%; border-collapse: collapse; margin: 6px 0 10px 0; font-size: 8.6pt; break-inside: avoid; }}
  th {{ background: #064A56; color: #FFFFFF; text-align: left; padding: 5px 7px; font-weight: 600; border: 1px solid #064A56; }}
  td {{ padding: 4.5px 7px; border: 1px solid #D5E0E2; vertical-align: top; }}
  tr:nth-child(even) td {{ background: #F4F8F9; }}
  tr.win td {{ background: #E4F1F3; font-weight: 600; }}
  .fig {{ text-align: center; margin: 8px 0 10px 0; break-inside: avoid; }}
  .fig img {{ max-width: 100%; height: auto; border: 1px solid #E2EAEB; border-radius: 3px; }}
  .cap {{ font-size: 8.4pt; color: #455A60; font-style: italic; margin-top: 3px; }}
  .page-break {{ break-before: page; }}
</style>
</head>
<body>
  <h1>Freight Rate Prediction — Validation &amp; Modeling Report</h1>
  <div class="sub">Spotter Machine Learning Engineer Assessment &nbsp;|&nbsp; Train/Validation Split, Data Forensics &amp; December 2025 Curve</div>

  <h2>1. Train/Test Split &amp; Validation Approach</h2>
  <p><code>train_test.csv</code> spans Jan 1 – Oct 31, 2025 (48,000 rows), whereas <code>validation.csv</code> spans Nov 1 – Dec 31, 2025 (12,000 rows) and introduces 8 unseen cities and 736 unseen lanes. Random K-fold CV leaks same-day/same-week macro <code>market_index</code> regimes and overstates generalization. We designed a three-part validation suite where all medians, outlier cutoffs, scalers, and models fit strictly inside each training slice:</p>
  <ul>
    <li><strong>Primary 2-Month Out-of-Time Holdout (Jan–Aug &rarr; Sep–Oct):</strong> Evaluates 9,523 strictly future rows, mirroring the exact 2-month Nov–Dec forecast horizon.</li>
    <li><strong>Expanding Monthly Folds (Aug, Sep, Oct):</strong> Tests stability month-by-month; caught a critical tree-clamping failure where allowing Stage-2 trees to split on raw <code>days</code> caused October Clean MAE to spike from $33.24 to $77.45.</li>
    <li><strong>8-City Spatial Cold-Start Holdout (n = 12,562):</strong> Holds out 8 entire cities from training to mirror the 8 unseen validation cities and verify continuous geospatial features.</li>
    <li><strong>Honest 10-Month Blind Spot:</strong> Because labeled history ends Oct 31, local CV cannot directly observe US Thanksgiving or Christmas surges; we avoid inventing unsupported holiday spikes and rely on conservative linear trend + weekly seasonality + <code>market_index</code>.</li>
  </ul>

  <h2>2. Key Data-Quality Catches &amp; Preprocessing</h2>
  <table>
    <tr><th>Data Issue</th><th>Observed Impact</th><th>Applied Fix &amp; Empirical Verification</th></tr>
    <tr><td><code>quote_signal</code> regime shift</td><td>Flips +0.49 &rarr; &minus;0.47 &rarr; noise (Aug &amp; Nov–Dec)</td><td>Dropped feature. 3-arm Aug ablation: Dropped $37.98 vs. Raw $112.76 vs. Regime-aligned $242.71 Clean MAE.</td></tr>
    <tr><td>Negative <code>weight</code> sign-flips</td><td>0.61% train / 1.21% val (&minus;47.5k to &minus;5k lb)</td><td>Added <code>weight_was_negative</code> + <code>weight_missing</code> flags; <code>abs(weight)</code> + train median (31,496 lb).</td></tr>
    <tr><td>Missing <code>market_index</code></td><td>0.78% train / 2.08% val nulls (within-day std &approx; 0.025)</td><td>Imputed using same-date median <code>market_index</code> (fallback to train median).</td></tr>
    <tr><td>~1.4% corrupted targets</td><td>675 train rows &lt; $1.20/mi or &gt; $3.60/mi (up to $25,533)</td><td>Filtered [1.2, 3.6] in Stage-1 training + L1 loss in Stage 2; evaluated on both Raw &amp; Clean MAE.</td></tr>
    <tr><td>8 unseen cities &amp; 70-mi floor</td><td>736 unseen val lanes; short hauls clamped at 70 mi</td><td>Used continuous Haversine, capped circuity [1.0, 2.5], bearing sin/cos, and coordinates.</td></tr>
  </table>
  <div class="fig">
    <img src="data:image/png;base64,{_img_b64(QS_CHART)}" style="width:94%;">
    <div class="cap">Figure 1: Monthly quote_signal regime flips in training and collapse into uncorrelated noise in August and Nov–Dec validation.</div>
  </div>

  <div class="page-break"></div>
  <h2>3. Model Selection &amp; Benchmark Results</h2>
  <p>We predict rate-per-mile (<code>rpm = posted_rate / distance</code>) and reconstruct dollar rates as <code>predicted_rpm &times; distance</code>. Standard tree ensembles cannot extrapolate linear time trends past Oct 31, while a pure linear model misses non-linear lane and equipment interactions. <strong>Option C</strong> combines Stage-1 <code>Ridge(alpha=50.0)</code> (linear <code>days</code> trend, <code>market_index</code>, <code>1/distance</code>, and day-of-week sin/cos; avoiding annual <code>doy</code> harmonics that bent Sep–Oct downward after June) with Stage-2 <code>HistGradientBoostingRegressor</code> (<code>loss="absolute_error"</code>, excluding <code>days</code> so trees cannot clamp onto late-September surges). Unweighted <code>rpm</code> training ($49.86 Clean MAE) outperformed distance-weighted training ($52.69) and <code>market_index</code>-normalized targets ($65.60) because 30&times; upweighting on 3,000-mile hauls starved tree splits on shorter loads.</p>
  <table>
    <tr><th>Model / Ablation (Sep–Oct 2-Month Holdout)</th><th>Raw MAE</th><th>Clean MAE</th><th>Median AE</th><th>Clean rpm R&sup2;</th></tr>
    <tr><td>Option A: Ridge baseline (weighted, clean train)</td><td>$114.93</td><td>$59.11</td><td>$40.09</td><td>0.9200</td></tr>
    <tr><td>Option A: Ridge baseline (unweighted, clean train)</td><td>$114.69</td><td>$58.88</td><td>$39.69</td><td>0.9247</td></tr>
    <tr><td>Option A: Ridge baseline (log_rpm, weighted)</td><td>$114.58</td><td>$58.76</td><td>$40.79</td><td>0.9196</td></tr>
    <tr><td>Option B: Standalone HistGB (L1 loss, weighted)</td><td>$116.90</td><td>$61.17</td><td>$41.09</td><td>0.9202</td></tr>
    <tr><td>Option C: Hybrid (distance-weighted)</td><td>$108.55</td><td>$52.69</td><td>$35.10</td><td>0.9381</td></tr>
    <tr><td>Option C: Hybrid (rpm / market_index normalized)</td><td>$121.27</td><td>$65.60</td><td>$46.07</td><td>0.8988</td></tr>
    <tr class="win"><td>Option C: Hybrid (unweighted, no days in S2) [Selected]</td><td>$105.76</td><td>$49.86</td><td>$32.84</td><td>0.9443</td></tr>
  </table>
  <table>
    <tr><th>Additional Validation Check (Clean MAE)</th><th>Option A (Ridge)</th><th>Option C (Unweighted)</th><th>Key Takeaway</th></tr>
    <tr><td>Expanding Fold: Aug (Train Jan–Jul)</td><td>$45.35</td><td>$36.22</td><td>Hybrid cuts error by $9.13.</td></tr>
    <tr><td>Expanding Fold: Sep (Train Jan–Aug)</td><td>$70.42</td><td>$61.57</td><td>Captures non-linear Q3 residuals.</td></tr>
    <tr><td>Expanding Fold: Oct (Train Jan–Sep)</td><td>$44.11</td><td>$33.24</td><td>Dropping days from S2 avoids $77.45 spike.</td></tr>
    <tr><td>8-City Spatial Cold-Start (n = 12,562)</td><td>$48.94</td><td>$40.71</td><td>Geospatial features generalize cleanly.</td></tr>
  </table>

  <h2>4. Fixed December 2025 Prediction Chart</h2>
  <p><code>december_chart_inputs.csv</code> holds route and load inputs constant (Lexington &rarr; Fort Wayne, 360 miles, Dry Van, 32,000 lb) across Dec 1–31, 2025 while omitting coordinates and <code>market_index</code>. We looked up exact Lexington (36.99152, &minus;84.99876) and Fort Wayne (41.31561, &minus;85.36206) coordinates from <code>train_test.csv</code> and compared Path A (train-only calendar projection: mean $841.52) vs. Path B (transductive batch daily median from <code>validation.csv</code>: mean $843.18, valid since targets are absent). Both agree closely; Path B drives the submitted chart below (with causal trailing medians recommended for live API serving).</p>
  <div class="fig">
    <img src="data:image/png;base64,{_img_b64(DEC_CHART)}" style="width:98%;">
    <div class="cap">Figure 2: Fixed December 2025 predicted rate curve generated by score.py (smooth Wed–Thu peaks and gentle year-end rise).</div>
  </div>
  <div class="fig">
    <img src="data:image/png;base64,{_img_b64(PATH_CHART)}" style="width:95%;">
    <div class="cap">Figure 3: Side-by-side comparison of Path B (validation daily median market_index) vs. Path A (train-only calendar projection).</div>
  </div>
</body>
</html>"""

    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8") as tmp:
        tmp.write(html)
        tmp_path = Path(tmp.name)
    try:
        subprocess.run(
            [
                browser,
                "--headless",
                "--disable-gpu",
                "--no-pdf-header-footer",
                f"--print-to-pdf={OUT_PDF.resolve()}",
                tmp_path.as_uri(),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=30,
        )
        print(f"Saved final PDF report: {OUT_PDF}")
    finally:
        tmp_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
