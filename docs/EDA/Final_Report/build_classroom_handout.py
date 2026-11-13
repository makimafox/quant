from pathlib import Path
import argparse
import csv
import hashlib
import json

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "reports/figures/2026-11-07_00-33-40_xauusd_phase15_1_daily_volatility"
PHASE12 = ROOT / "reports/figures/2026-11-06_20-09-42_xauusd_phase12_exploratory"
RIDGE = ROOT / "reports/figures/2026-11-07_01-08-42_xauusd_phase15_2_ridge_variance"
AUDIT = ROOT / "reports/figures/2026-11-07_09-38-41_xauusd_phase15_2_audit"
PHASE15_3 = ROOT / "reports/figures/2026-11-07_10-26-13_xauusd_phase15_3_fair_cutoff"
OUT = ROOT / "output/pdf/XAUUSD_Volatility_Baselines_Classroom_Handout.pdf"

NAVY = colors.HexColor("#12263A")
GOLD = colors.HexColor("#C89B3C")
INK = colors.HexColor("#1D2935")
MUTED = colors.HexColor("#586777")
PALE = colors.HexColor("#F3F5F7")
RULE = colors.HexColor("#D7DEE5")
WHITE = colors.white
MODEL_LABELS = {
    "training_mean_variance": "Training mean variance",
    "training_median_variance": "Training median variance",
    "last_daily_variance_persistence": "Last-observation persistence",
    "rolling_daily_variance": "Rolling-20 variance",
    "ewma_daily_variance": "Fixed EWMA (0.94)",
    "garch11_training_bic_selected": "GARCH(1,1)",
    "ridge": "Ridge (12 fixed features)",
}

styles = getSampleStyleSheet()
styles.add(ParagraphStyle(
    name="CoverTitle", parent=styles["Title"], fontName="Helvetica-Bold",
    fontSize=25, leading=30, textColor=NAVY, alignment=TA_LEFT,
    spaceAfter=8 * mm,
))
styles.add(ParagraphStyle(
    name="DeckTitle", parent=styles["Heading1"], fontName="Helvetica-Bold",
    fontSize=19, leading=23, textColor=NAVY, spaceBefore=1 * mm,
    spaceAfter=4 * mm,
))
styles.add(ParagraphStyle(
    name="Section", parent=styles["Heading2"], fontName="Helvetica-Bold",
    fontSize=12, leading=15, textColor=NAVY, spaceBefore=3 * mm,
    spaceAfter=2 * mm,
))
styles.add(ParagraphStyle(
    name="BodyQ", parent=styles["BodyText"], fontName="Helvetica",
    fontSize=9.2, leading=13.2, textColor=INK, spaceAfter=2.2 * mm,
))
styles.add(ParagraphStyle(
    name="SmallQ", parent=styles["BodyText"], fontName="Helvetica",
    fontSize=7.5, leading=10, textColor=MUTED, spaceAfter=1.2 * mm,
))
styles.add(ParagraphStyle(
    name="Callout", parent=styles["BodyText"], fontName="Helvetica-Bold",
    fontSize=10, leading=14, textColor=NAVY, spaceAfter=1 * mm,
))
styles.add(ParagraphStyle(
    name="TableHeaderQ", parent=styles["BodyText"], fontName="Helvetica-Bold",
    fontSize=7.7, leading=9.5, textColor=WHITE,
))
styles.add(ParagraphStyle(
    name="TableCellQ", parent=styles["BodyText"], fontName="Helvetica",
    fontSize=7.6, leading=9.5, textColor=INK,
))
styles.add(ParagraphStyle(
    name="TableCellBoldQ", parent=styles["BodyText"], fontName="Helvetica-Bold",
    fontSize=7.6, leading=9.5, textColor=NAVY,
))
styles.add(ParagraphStyle(
    name="CenteredSmallQ", parent=styles["SmallQ"], alignment=TA_CENTER,
))


def P(text, style="BodyQ"):
    return Paragraph(text, styles[style])


def read_json(path):
    return json.loads(path.read_text())


def verify_run_manifest(run_dir):
    manifest = read_json(run_dir / "manifest.json")
    mismatches = []
    for relative_path, expected in manifest.get("artifacts", {}).items():
        path = run_dir / relative_path
        if not path.is_file():
            mismatches.append(f"missing: {relative_path}")
            continue
        content = path.read_bytes()
        if len(content) != expected["bytes"]:
            mismatches.append(f"size mismatch: {relative_path}")
        if hashlib.sha256(content).hexdigest() != expected["sha256"]:
            mismatches.append(f"SHA-256 mismatch: {relative_path}")
    if mismatches:
        raise RuntimeError(f"Manifest verification failed for {run_dir}: {mismatches[:10]}")
    return len(manifest.get("artifacts", {}))


def metric_rows(metrics):
    horizons = sorted(metrics, key=int)
    names = [name for name in MODEL_LABELS if name in metrics[horizons[0]]["pooled_metrics"]]
    rows = [["Forecast", *[f"h = {h}" for h in horizons]]]
    winners = {}
    for horizon in horizons:
        scores = metrics[horizon]["pooled_metrics"]
        winners[horizon] = min(scores, key=lambda name: scores[name]["qlike"])
    for name in names:
        values = []
        for horizon in horizons:
            score = metrics[horizon]["pooled_metrics"][name]["qlike"]
            value = f"{score:,.3f}"
            if winners[horizon] == name:
                value = f"<b>{value}</b>"
            values.append(value)
        rows.append([MODEL_LABELS[name], *values])
    return rows, winners, horizons


def ridge_rows(decisions):
    trials = decisions["fallback"]["observed_trials"]
    target_trials = {
        str(item["horizon"]): item for item in trials
        if item.get("target") == "forward_realized_volatility"
    }
    rows = [["Horizon", "Candidate Ridge", "Parent Ridge", "Train mean", "Historical vol", "Outcome"]]
    for horizon in sorted(target_trials, key=int):
        item = target_trials[horizon]
        pooled = item["pooled_metrics"]
        rows.append([
            horizon,
            f"{pooled['candidate_ridge']['rmse']:.6f}" if "candidate_ridge" in pooled else "Not fitted",
            f"{pooled['parent_ridge']['rmse']:.6f}",
            f"{pooled['training_mean']['rmse']:.6f}",
            f"{pooled['historical_volatility']['rmse']:.6f}",
            item["decision"],
        ])
    return rows


def matched_ridge_rows(metrics):
    names = ["ridge", "ewma_daily_variance", "garch11_training_bic_selected",
             "training_mean_variance", "rolling_daily_variance"]
    labels = ["Ridge", "EWMA (0.94)", "GARCH(1,1)", "Training mean", "Rolling-20"]
    rows = [["Horizon", *labels]]
    for h in sorted(metrics["horizons"], key=int):
        scores = metrics["horizons"][h]["pooled_metrics"]
        rows.append([h, *[f"{scores[name]['qlike']:.3f}" for name in names]])
    return rows


def redundancy_rows(redundancy):
    names = {
        "abs_return_lag1": "Absolute return",
        "squared_return_lag1": "Squared return",
        "parkinson_variance_lag1": "Parkinson variance",
        "log_range_lag1": "Log range",
        "garman_klass_variance_lag1": "Garman-Klass",
        "rogers_satchell_variance_lag1": "Rogers-Satchell",
    }
    rows = [["Pair", "Spearman rho", "Reading"]]
    for pair in redundancy["pairs"]:
        left = names.get(pair["feature_a"], pair["feature_a"])
        right = names.get(pair["feature_b"], pair["feature_b"])
        rho = pair["spearman_rho"]
        reading = "Same rank ordering" if abs(rho) == 1 else "Highly related estimators"
        rows.append([f"{left} / {right}", f"{rho:.4f}", reading])
    return rows


def display_path(path):
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return Path(path).as_posix()


def chart(relpath, width=168 * mm, run_dir=RUN):
    image = Image(str(run_dir / relpath))
    source_width, source_height = image.imageWidth, image.imageHeight
    image.drawWidth = width
    image.drawHeight = width * source_height / source_width
    image.hAlign = "CENTER"
    return image


def table(rows, widths, header=True, aligns=None, compact=False):
    cooked = []
    for ri, row in enumerate(rows):
        style = "TableHeaderQ" if header and ri == 0 else "TableCellQ"
        cooked.append([Paragraph(str(value), styles[style]) for value in row])
    t = Table(cooked, colWidths=widths, repeatRows=1 if header else 0, hAlign="LEFT")
    commands = [
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 1.5 if compact else 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5 if compact else 4),
        ("LINEBELOW", (0, -1), (-1, -1), 0.6, RULE),
        ("INNERGRID", (0, 1 if header else 0), (-1, -1), 0.35, RULE),
        ("BOX", (0, 0), (-1, -1), 0.55, RULE),
    ]
    if header:
        commands.extend([
            ("BACKGROUND", (0, 0), (-1, 0), NAVY),
            ("LINEBELOW", (0, 0), (-1, 0), 0.8, GOLD),
        ])
    body_start = 1 if header else 0
    for row_index in range(body_start, len(rows)):
        if (row_index - body_start) % 2 == 1:
            commands.append(("BACKGROUND", (0, row_index), (-1, row_index), PALE))
    if aligns:
        for col, align in aligns.items():
            commands.append(("ALIGN", (col, body_start), (col, -1), align))
    t.setStyle(TableStyle(commands))
    return t


def page_chrome(canvas, doc):
    canvas.saveState()
    width, height = A4
    canvas.setFillColor(NAVY)
    canvas.rect(0, height - 6 * mm, width, 6 * mm, stroke=0, fill=1)
    canvas.setStrokeColor(RULE)
    canvas.setLineWidth(0.5)
    canvas.line(20 * mm, 15 * mm, width - 20 * mm, 15 * mm)
    canvas.setFont("Helvetica", 7)
    canvas.setFillColor(MUTED)
    canvas.drawString(20 * mm, 10 * mm, "XAUUSD daily volatility | Academic classroom research")
    canvas.drawRightString(width - 20 * mm, 10 * mm, f"{doc.page}")
    canvas.restoreState()


def build(run_dir=RUN, phase12_dir=PHASE12, ridge_dir=RIDGE, audit_dir=AUDIT, output_path=OUT,
          phase15_3_dir=PHASE15_3):
    run_dir = Path(run_dir)
    phase12_dir = Path(phase12_dir)
    ridge_dir = Path(ridge_dir)
    audit_dir = Path(audit_dir)
    output_path = Path(output_path)
    phase15_3_dir = Path(phase15_3_dir)
    current_manifest_count = verify_run_manifest(run_dir)
    phase12_manifest_count = verify_run_manifest(phase12_dir)
    ridge_manifest_count = verify_run_manifest(ridge_dir)
    audit_manifest_count = verify_run_manifest(audit_dir)
    phase15_3_manifest_count = verify_run_manifest(phase15_3_dir)
    run_summary = read_json(run_dir / "run_summary.json")
    protocol = read_json(run_dir / "frozen_protocol.json")
    feature_catalog = read_json(run_dir / "feature_catalog.json")
    feature_redundancy = read_json(run_dir / "feature_redundancy.json")
    phase12_decisions = read_json(phase12_dir / "research_decisions.json")
    ridge_metrics = read_json(ridge_dir / "model_metrics.json")
    audit_summary = read_json(audit_dir / "run_summary.json")
    audit_paired = read_json(audit_dir / "paired_loss_metrics.json")
    fair_metrics = read_json(phase15_3_dir / "model_metrics.json")
    with (phase15_3_dir / "paired_loss_report.csv").open(newline="") as stream:
        fair_intervals = list(csv.DictReader(stream))
    pooled_metrics = read_json(run_dir / "fold_metrics.json")["folds"]
    input_info = run_summary["input_source"]
    cutoff = protocol["development_cutoff_exclusive_utc"][:10]
    pooled_rows, winners, horizons = metric_rows(pooled_metrics)
    prior_ridge_rows = ridge_rows(phase12_decisions)
    feature_count = feature_catalog["feature_count"]
    feature_pairs = redundancy_rows(feature_redundancy)
    displayed_run_dir = display_path(run_dir)
    displayed_phase12_dir = display_path(phase12_dir)
    displayed_ridge_dir = display_path(ridge_dir)
    displayed_phase15_3_dir = display_path(phase15_3_dir)
    winner_text = ", ".join(f"h={h}: {MODEL_LABELS.get(winners[h], winners[h])}" for h in horizons)
    distinct_winners = set(winners.values())
    if len(distinct_winners) == 1:
        main_result = f"{MODEL_LABELS.get(next(iter(distinct_winners)), next(iter(distinct_winners)))} had the lowest pooled QLIKE at all evaluated horizons. "
    else:
        main_result = f"Lowest pooled QLIKE by horizon: {winner_text}. "
    ewma_interval_crosses = any(
        pooled_metrics[h]["paired_qlike_bootstrap_vs_training_mean"]["ewma_daily_variance"]["fold_stratified_interval_95pct"][0] <= 0 <=
        pooled_metrics[h]["paired_qlike_bootstrap_vs_training_mean"]["ewma_daily_variance"]["fold_stratified_interval_95pct"][1]
        for h in horizons
    )
    garch_interval_crosses = any(
        pooled_metrics[h]["paired_qlike_bootstrap_vs_training_mean"]["garch11_training_bic_selected"]["fold_stratified_interval_95pct"][0] <= 0 <=
        pooled_metrics[h]["paired_qlike_bootstrap_vs_training_mean"]["garch11_training_bic_selected"]["fold_stratified_interval_95pct"][1]
        for h in horizons
    )
    bootstrap_interpretation = (
        "The EWMA comparison against the training mean has at least one interval that crosses zero. "
        if ewma_interval_crosses else
        "The EWMA comparison against the training mean has no interval crossing zero in this run. "
    ) + (
        "At least one GARCH interval crosses zero. " if garch_interval_crosses else
        "No GARCH interval crosses zero in this run. "
    ) + "These intervals are descriptive, unadjusted for multiple comparisons, and not model-selection gates."

    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(output_path), pagesize=A4,
        rightMargin=20 * mm, leftMargin=20 * mm,
        topMargin=15 * mm, bottomMargin=20 * mm,
        title="XAUUSD Volatility Baselines - Classroom Handout",
        author="Quant research project",
        subject="Exploratory volatility EDA and forecasting baselines",
    )
    story = []

    # Page 1: Scope and data.
    story += [Spacer(1, 8 * mm), P("XAUUSD Daily Volatility", "CoverTitle"),
              P("Real-data EDA and forecast baseline comparison", "DeckTitle"),
              P("Classroom handout | 7 November 2026 | Exploratory research", "SmallQ"),
              Spacer(1, 4 * mm)]
    callout = Table([[P("Main result", "Callout"), P(
        main_result + "The result is exploratory and does not establish a deployable forecast.", "BodyQ")]],
        colWidths=[34 * mm, 130 * mm])
    callout.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), PALE), ("BOX", (0, 0), (-1, -1), 0.8, RULE),
        ("LINEBEFORE", (0, 0), (0, -1), 2.4, GOLD), ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 9), ("RIGHTPADDING", (0, 0), (-1, -1), 9),
        ("TOPPADDING", (0, 0), (-1, -1), 7), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    story += [callout, P("Study data", "Section"), P(
        f"The benchmark reads {input_info['row_count']:,} real daily XAUUSD OHLC records from the project's PostgreSQL "
        f"<font name='Courier'>market_prices</font> table. The sample runs from {input_info['date_start']} through "
        f"{input_info['date_end']}; the exclusive cutoff is {cutoff}. The source label is "
        f"{', '.join(input_info['source_labels'])} and the provider-symbol field is "
        f"{', '.join(input_info['provider_symbols'])}. That field does not independently authenticate a feed.")]
    story += [table([
        ["Item", "Study definition"],
        ["Observed input", "Real warehouse OHLC and close prices; no synthetic observations"],
        ["Features", f"{feature_count} lagged features engineered from observed OHLC/close values"],
        ["Target", "Cumulative future squared close-to-close log returns, horizons 1 / 5 / 20"],
        ["Forecast origin", "After the current bar is assumed complete; historical clock not authenticated"],
        ["Scope", "Educational EDA and baseline comparison; no live trading or deployment"],
    ], [35 * mm, 129 * mm]), Spacer(1, 3 * mm),
    P("Real features and real targets", "Section"), P(
        "Feature engineering here means transforming actual rows into quantities such as lagged returns, "
        "OHLC range estimators and rolling variance. The forward targets are also calculated from actual "
        "future close observations. Synthetic fixtures used elsewhere are software checks only; none enter "
        "the empirical result reported here.")]

    # Page 2: Target and evaluation.
    story += [PageBreak(), P("Target and validation", "DeckTitle"),
              P("The target is forward realized variance: the sum of the next h squared log returns. "
                "It is cumulative and unannualized. Targets crossing the development cutoff are excluded.")]
    story += [table([
        ["Horizon", "Target", "Interpretation"],
        ["h = 1", "r[t+1]^2", "Next-observation squared log return"],
        ["h = 5", "sum r[t+1:t+5]^2", "Five-observation cumulative realized variance"],
        ["h = 20", "sum r[t+1:t+20]^2", "Twenty-observation cumulative realized variance"],
    ], [25 * mm, 55 * mm, 84 * mm]),
    P("Walk-forward design", "Section"), P(
        "Three expanding chronological outer folds were used at each horizon. Training labels whose "
        "outcome intervals overlap evaluation intervals are purged. Each forecast uses only the return "
        "history available through its origin under the assumed after-close timing. GARCH distribution "
        "choice is made from training data by BIC. Inner folds were scaffolded but not used for tuning.")]
    story += [table([
        ["Forecast", "How it works"],
        ["Training mean / median", "Constant variance level estimated from training targets"],
        ["Persistence", "Extends the latest daily variance through the forecast horizon"],
        ["Rolling-20", "Uses a trailing 20-observation daily variance average"],
        ["EWMA, lambda 0.94", "Weights recent squared returns more heavily, with fixed decay"],
        ["GARCH(1,1)", "Models conditional variance persistence; Gaussian or Student-t chosen on training BIC"],
    ], [40 * mm, 124 * mm]), Spacer(1, 3 * mm), P(
        "QLIKE scores variance forecasts against realized variance; lower is better within a horizon. "
        "Its normalized values can be negative. Comparisons across horizons are not meaningful because "
        "the target scale changes.", "SmallQ")]

    # Page 3: Results.
    story += [PageBreak(), P("Variance forecast baselines", "DeckTitle"),
              P("Pooled QLIKE across the three expanding outer folds. Lower values indicate a better "
                "score within the same horizon; the bold entry is the lowest in that column.")]
    story += [table(pooled_rows, [70 * mm, 31 * mm, 31 * mm, 32 * mm], aligns={1:"RIGHT",2:"RIGHT",3:"RIGHT"})]
    story += [Spacer(1, 3 * mm), chart("plots/baseline_qlike.png", width=160 * mm, run_dir=run_dir),
              P(f"Lowest pooled QLIKE by horizon: {winner_text}. {bootstrap_interpretation}")]

    # Page 4: Feature EDA.
    story += [PageBreak(), P("Features from observed OHLC", "DeckTitle"), P(
        f"The run constructed {feature_count} one-bar-lagged features for descriptive EDA and later used the complete panel "
        "in one fixed Ridge model. It did not score features individually or select any. The redundancy analysis found "
        f"{len(feature_pairs) - 1} near-duplicate pairs.")]
    story += [table([
        ["Feature group", "Examples"],
        ["Close-return", "Absolute return; squared return"],
        ["OHLC variance estimators", "Parkinson; Garman-Klass; Rogers-Satchell"],
        ["Bar shape", "Log high/low range; log close/open body; log overnight gap"],
        ["Trailing variability", "5- and 20-observation realized variance; variance-of-variance"],
        ["Smoothing", "Fixed-decay EWMA variance"],
    ], [45 * mm, 119 * mm]), Spacer(1, 2 * mm), chart("plots/feature_redundancy.png", width=148 * mm, run_dir=run_dir),
    P("Redundancy evidence", "Section"), table(feature_pairs, [72 * mm, 32 * mm, 60 * mm]), P(
        "These relationships suggest avoiding duplicate representations in a later model. They do not "
        "show that any feature improves a forecast.")]

    # Page 5: Observed dynamics and target scale.
    story += [PageBreak(), P("Volatility and target behavior", "DeckTitle"),
              P("The plots summarize the real sample used by the baseline workflow. Each horizon's "
                "realized-variance target is nonnegative and becomes more aggregated as h increases.")]
    story += [chart("plots/volatility_panel.png", width=165 * mm, run_dir=run_dir), Spacer(1, 2 * mm),
              chart("plots/target_distributions.png", width=165 * mm, run_dir=run_dir),
              P("The target distribution is skewed: a small number of high-variance outcomes can "
                "influence average-error scores. The validation remains chronological, but overlapping "
                "multi-observation targets reduce the effective amount of independent information.")]

    # Page 6: Ridge and scope.
    story += [PageBreak(), P("What the earlier Ridge experiment found", "DeckTitle"), P(
        "Phase 12 tested a one-bar-lagged, trailing-20-observation Parkinson range feature with Ridge "
        "against forward realized volatility (the square root of cumulative future squared log returns). "
        "It used RMSE and a different saved source snapshot/protocol. Do not compare its RMSE numbers "
        "numerically with the QLIKE results on the previous page.")]
    story += [table(prior_ridge_rows, [15 * mm, 27 * mm, 25 * mm, 24 * mm, 28 * mm, 45 * mm]),
    P("At h=1, the feature addition lowered Ridge RMSE slightly relative to the parent Ridge but did not "
      "beat the training-mean baseline. At h=5 and h=20 the feature candidate was pruned for redundancy "
      "before fitting; those rows show baseline comparisons only. No feature was selected.")]
    story += [P("Limits and classroom discussion", "Section"), table([
        ["Evidence permits", "Evidence does not establish"],
        ["Describe real daily XAUUSD behavior and compare saved development baselines", "Authenticated historical feed, bar completion, or point-in-time availability"],
        ["Show how range estimators can be engineered from actual OHLC rows", "Individual feature contributions or feature selection"],
        ["Discuss chronological folds, purge rules, loss functions and model assumptions", "Independent validation, trading performance, or readiness for deployment"],
    ], [82 * mm, 82 * mm]),
    P("Source note: PostgreSQL table <font name='Courier'>market_prices</font>, symbol XAUUSD; source label TradingView; provider-symbol label OANDA:XAUUSD. The user's stated non-profit academic research basis is recorded in the run metadata; it is not represented here as independent vendor authorization. The workflow is educational and exploratory only.", "SmallQ"),
    P("Reproduction", "Section"), P(
        "Run <font name='Courier'>PYTHONPATH=src ./.venv/bin/python src/quant/eda/phase15_1_real_baseline.py</font> "
        f"against the configured PostgreSQL warehouse. The script applies the exclusive {cutoff} cutoff "
        "and writes a timestamped run directory. The canonical benchmark protocol, source digest, "
        f"fold predictions, model cards, figures, and artifact hashes are in "
        f"<font name='Courier'>{displayed_run_dir}</font> ({current_manifest_count} verified files). "
        f"The earlier Ridge result is under <font name='Courier'>{displayed_phase12_dir}</font> "
        f"({phase12_manifest_count} verified files).", "SmallQ")]

    # Page 7: matched feature-model comparison.
    story += [PageBreak(), P("Matched Ridge comparison", "DeckTitle"), P(
        "A single Ridge model used all 12 existing lagged features together. The target, eligible origins and outer folds "
        "match the EWMA/GARCH run exactly. Alpha was selected by inner-fold QLIKE from "
        "0.1, 1 and 10. Features were median-imputed and standardized using each training fold only. Ridge was fit "
        "to log variance and exponentiated to produce positive variance forecasts.")]
    story += [table(matched_ridge_rows(ridge_metrics), [24 * mm, 30 * mm, 27 * mm, 27 * mm, 27 * mm, 29 * mm]),
              Spacer(1, 4 * mm), chart("ridge_baseline_comparison.png", width=165 * mm, run_dir=ridge_dir),
              P("EWMA had the lowest QLIKE at every tested horizon. Ridge did not beat EWMA, training mean, or rolling-20 "
                "at any horizon. Independent paired block-bootstrap intervals favoring EWMA were below zero "
                "at all three horizons, including simultaneous intervals across horizons. "
                "The Ridge features stop at t-1 while EWMA includes the return through t, so their information cutoffs differ. "
                "This is a negative result for one fixed model configuration, not proof that "
                "all feature models fail."), P("Design and interpretation limits", "Section"), table([
        ["Protocol element", "Specification"],
        ["Data", "Same real warehouse XAUUSD snapshot; no synthetic X or y"],
        ["Inputs", "All 12 derived features from observed OHLC/close rows; no individual feature selection"],
        ["Validation", "Three expanding chronological folds; overlapping training labels purged"],
        ["Uncertainty", "Independent audit: 10,000 circular moving-block resamples; simultaneous intervals across horizons"],
        ["Status", "Exploratory development evidence; not verified PIT or independently validated"],
    ], [38 * mm, 126 * mm]), P(
        f"Comparison artifacts and exact matched predictions are in <font name='Courier'>{displayed_ridge_dir}</font> "
        f"({ridge_manifest_count} verified files). Reproduce with <font name='Courier'>PYTHONPATH=src ./.venv/bin/python "
        "src/quant/eda/phase15_2_real_ridge.py</font> and the Phase 15.1 baseline run path. The result supports "
        "stopping the current OHLC feature-search family unless new evidence motivates a distinct preregistered question.", "SmallQ")]

    # Page 8: independent audit and comparability limits.
    story += [PageBreak(), P("Independent audit of the Ridge comparison", "DeckTitle"), P(
        f"An independent reference implementation re-scored {audit_summary['matched_rows']:,} saved forecast origins. "
        "No models were refit. Exact keys, horizon targets, fold boundaries, forecast positivity and saved QLIKE values passed the frozen checks.")]
    conservative_rows = [["Horizon", "Origins", "Mean Ridge - EWMA", "Median", "Block", "Simultaneous 95% interval"]]
    for h in ("1", "5", "20"):
        item = audit_paired[h]
        longest = max(item["bootstrap_intervals"], key=lambda x: x["block_length"])
        lo, hi = longest["bonferroni_simultaneous_95_interval_3_horizons"]
        conservative_rows.append([h, f"{item['n']:,}", f"{item['mean_ridge_minus_ewma']:.3f}",
                                  f"{item['median_ridge_minus_ewma']:.3f}", str(longest["block_length"]),
                                  f"[{lo:.3f}, {hi:.3f}]"])
    story += [table(conservative_rows, [19 * mm, 22 * mm, 31 * mm, 25 * mm, 20 * mm, 47 * mm]),
              P("Positive Ridge-minus-EWMA values favor EWMA. Intervals use 10,000 within-fold circular block-bootstrap samples, with the longest prespecified block length shown and Bonferroni adjustment across three horizons. They describe this adaptive development sample and are not independent confirmation."),
              chart("paired_loss_intervals.png", width=150 * mm, run_dir=audit_dir),
              P("At h=1, a few shock-period underforecasts dominate the mean gap: the largest paired difference is 2,266.97 on 2020-08-17, while the median is -0.202. At h=20 the third fold slightly favors Ridge.")]
    story += [P("Information cutoff", "Section"), P(
        "The forecasts do not use identical information sets: Ridge features stop at t-1, while EWMA includes the return through t. Both are causal only under the assumed after-close origin. The score ranking compares these saved specifications under different cutoffs."),
              P("Real data, engineered features", "Section"), P(
        "Both empirical X and Y come from real warehouse price observations. Features computed from those observed rows are real-data transformations, not synthetic observations. Synthetic data are limited to software fixtures and do not enter forecast metrics."),
              P("Correction, next step and status", "Section"), P(
        "A saved per-fold metric table included a training-row count among forecast metrics. The independent audit excluded this bookkeeping field and confirmed the actual forecast scores. The runner now checks full keys and targets and excludes the field; the historical run is preserved. A proposed Phase 15.3 would compare fixed EWMA and GARCH baselines with a daily HAR-style Ridge proxy using one common completed-observation cutoff. It is not run."),
              P("Source label and historical availability remain unauthenticated; the recorded academic-use position is not independent source authorization. UNVERIFIED_EXPLORATORY_REAL; NOT VALIDATED / NOT FOR TRADING. No protected holdout was accessed.")]

    # Page 9: fair-cutoff seven-model comparison on real observations.
    fair_rows = [["Forecast", "h = 1", "h = 5", "h = 20"]]
    fair_names = [
        ("ewma_094_variance", "EWMA (0.94)"),
        ("rolling20_variance", "Rolling-20 variance"),
        ("training_mean_variance", "Training mean variance"),
        ("garch11_gaussian", "Gaussian GARCH(1,1)"),
        ("fixed_panel_ridge", "12-feature Ridge"),
        ("har_daily_ridge", "Daily HAR-style Ridge"),
        ("last_daily_variance_persistence", "Last-daily-variance persistence"),
    ]
    fair_winners = {h: min(fair_metrics[f"h{h}"]["model_metrics_common_subset"],
                          key=lambda name: fair_metrics[f"h{h}"]["model_metrics_common_subset"][name]["qlike"])
                    for h in (1, 5, 20)}
    for name, label in fair_names:
        values = []
        for h in (1, 5, 20):
            score = fair_metrics[f"h{h}"]["model_metrics_common_subset"][name]["qlike"]
            formatted = f"{score:,.3f}"
            if fair_winners[h] == name:
                formatted = f"<b>{formatted}</b>"
            values.append(formatted)
        fair_rows.append([label, *values])
    fair_interval_rows = [["Model minus EWMA", "h = 1: mean [FW 95% CI]",
                           "h = 5: mean [FW 95% CI]", "h = 20: mean [FW 95% CI]"]]
    interval_by_pair = {}
    for row in fair_intervals:
        if row["block_length"] == max(r["block_length"] for r in fair_intervals
                                       if r["horizon"] == row["horizon"] and r["candidate"] == row["candidate"]):
            interval_by_pair[(int(row["horizon"]), row["candidate"])] = (
                f"{float(row['mean_delta']):,.3f} [{float(row['familywise_95_low']):,.3f}, "
                f"{float(row['familywise_95_high']):,.3f}]"
            )
    for name, label in fair_names:
        if name == "ewma_094_variance":
            continue
        fair_interval_rows.append([label, *[interval_by_pair[(h, name)] for h in (1, 5, 20)]])
    story += [PageBreak(), P("Phase 15.3: one fair information cutoff", "DeckTitle"), P(
        "This completed-observation experiment uses the actual warehouse XAUUSD rows. At origin t, every forecast can use observed inputs through t; the target begins at t+1. This is an assumed after-close clock, not verified historical point-in-time availability. Engineered predictors are transformations of actual observed OHLC/close rows; no synthetic X or Y enters the empirical scores."),
        table([["Design", "Frozen implementation"],
               ["Observations", "2,076; 2016-11-06 through 2024-11-19; exclusive cutoff 2024-11-20"],
               ["Target / horizons", "Cumulative unannualized future squared log returns; h = 1, 5, 20 observations"],
               ["Evaluation", "Three expanding folds; overlapping labels purged by h rows; common keys for all seven models"],
               ["Uncertainty", "10,000 within-fold circular block resamples; seed 15153; Bonferroni across 18 model-horizon comparisons"],
               ["Status", "Exploratory adaptive-development evidence; not verified PIT, independent confirmation, or trading evidence"]],
              [35 * mm, 129 * mm]), P("Pooled QLIKE; lower is better within each horizon", "Section"),
        table(fair_rows, [66 * mm, 32 * mm, 32 * mm, 34 * mm]),
        P("EWMA had the lowest pooled QLIKE at all three horizons. No compared model beat it on pooled QLIKE. The persistence benchmark was very poor. Daily HAR-style Ridge uses daily proxies, not intraday HAR-RV.", "SmallQ"),
        P("Paired differences: candidate minus EWMA; positive favors EWMA. Longest prespecified block per pair shown. Full familywise 95% intervals:", "Section"),
        table(fair_interval_rows, [31 * mm, 44 * mm, 44 * mm, 45 * mm], compact=True),
        P("Some adjusted intervals cross zero, so the mean-score ranking is not uniformly separated under familywise uncertainty. The large h=1 Ridge and HAR-style gaps are concentrated in a shock-period underforecast (2020-08-10); dropping the single largest positive gap still leaves mean deltas of 4.269 and 10.131. Sensitivity and all 18 comparisons are preserved in the run artifacts.", "SmallQ"),
        P(f"Reproduction artifacts, source/code fingerprints, row forecasts, audits and figures: <font name='Courier'>{displayed_phase15_3_dir}</font> ({phase15_3_manifest_count} manifest-verified files). Reproducibility copy has the same manifest SHA-256. Decision: RESEARCH_NEGATIVE_RESULT; no basis for further model evolution from this benchmark alone.", "SmallQ")]

    doc.build(story, onFirstPage=page_chrome, onLaterPages=page_chrome)
    print(output_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the XAUUSD classroom handout from saved experiment runs.")
    parser.add_argument("--run-dir", type=Path, default=RUN, help="verified Phase 15.1 real baseline run directory")
    parser.add_argument("--phase12-dir", type=Path, default=PHASE12, help="verified retained Phase 12 Ridge run directory")
    parser.add_argument("--ridge-dir", type=Path, default=RIDGE, help="verified matched Phase 15.2 Ridge run directory")
    parser.add_argument("--audit-dir", type=Path, default=AUDIT, help="verified Phase 15.2 independent QLIKE audit directory")
    parser.add_argument("--phase15-3-dir", type=Path, default=PHASE15_3, help="verified Phase 15.3 fair-cutoff run directory")
    parser.add_argument("--output", type=Path, default=OUT, help="output PDF path")
    args = parser.parse_args()
    build(args.run_dir, args.phase12_dir, args.ridge_dir, args.audit_dir, args.output, args.phase15_3_dir)
