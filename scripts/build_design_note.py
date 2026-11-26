"""Build the six-page case design note from the executed evaluation and capacity outputs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
NAVY = colors.HexColor("#17364D")
TEAL = colors.HexColor("#167D82")
PALE = colors.HexColor("#EDF4F5")
PALE_BLUE = colors.HexColor("#EEF2F7")
INK = colors.HexColor("#24333D")
MUTED = colors.HexColor("#5A6B75")
LINE = colors.HexColor("#D7E0E4")
WHITE = colors.white
GOLD = colors.HexColor("#B7791F")


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise SystemExit(f"Missing {path}; run the evaluation and capacity CLI first.")
    return json.loads(path.read_text(encoding="utf-8"))


def lakh(value: float) -> str:
    return f"₹{value / 100_000:,.1f} lakh"


def inr(value: float) -> str:
    return f"₹{value:,.0f}"


def pct(value: float, places: int = 1) -> str:
    return f"{value * 100:.{places}f}%"


def metric(data: dict[str, Any], key: str) -> float:
    return float(data["metrics"][key])


def setup_styles() -> dict[str, ParagraphStyle]:
    font_regular = Path(r"C:\Windows\Fonts\arial.ttf")
    font_bold = Path(r"C:\Windows\Fonts\arialbd.ttf")
    if not font_regular.exists() or not font_bold.exists():
        raise SystemExit("Arial TTF fonts were not found; PDF font embedding is UNVERIFIED.")
    pdfmetrics.registerFont(TTFont("CaseSans", str(font_regular)))
    pdfmetrics.registerFont(TTFont("CaseSans-Bold", str(font_bold)))
    pdfmetrics.registerFontFamily("CaseSans", normal="CaseSans", bold="CaseSans-Bold")
    base = getSampleStyleSheet()
    return {
        "kicker": ParagraphStyle("Kicker", parent=base["Normal"], fontName="CaseSans-Bold", fontSize=8, leading=10, textColor=TEAL, spaceAfter=5),
        "title": ParagraphStyle("Title", parent=base["Title"], fontName="CaseSans-Bold", fontSize=25, leading=29, textColor=NAVY, alignment=TA_LEFT, spaceAfter=7),
        "subtitle": ParagraphStyle("Subtitle", parent=base["Normal"], fontName="CaseSans", fontSize=11, leading=15, textColor=MUTED, spaceAfter=9),
        "h1": ParagraphStyle("H1", parent=base["Heading1"], fontName="CaseSans-Bold", fontSize=18, leading=22, textColor=NAVY, spaceAfter=4),
        "h2": ParagraphStyle("H2", parent=base["Heading2"], fontName="CaseSans-Bold", fontSize=11, leading=14, textColor=TEAL, spaceBefore=5, spaceAfter=4),
        "body": ParagraphStyle("Body", parent=base["BodyText"], fontName="CaseSans", fontSize=9, leading=12.3, textColor=INK, spaceAfter=6),
        "small": ParagraphStyle("Small", parent=base["BodyText"], fontName="CaseSans", fontSize=7.8, leading=10.2, textColor=INK, spaceAfter=3),
        "tiny": ParagraphStyle("Tiny", parent=base["BodyText"], fontName="CaseSans", fontSize=6.8, leading=8.5, textColor=MUTED, spaceAfter=2),
        "table": ParagraphStyle("Table", parent=base["BodyText"], fontName="CaseSans", fontSize=7.8, leading=9.8, textColor=INK),
        "table_bold": ParagraphStyle("TableBold", parent=base["BodyText"], fontName="CaseSans-Bold", fontSize=7.8, leading=9.8, textColor=NAVY),
        "table_head": ParagraphStyle("TableHead", parent=base["BodyText"], fontName="CaseSans-Bold", fontSize=7.4, leading=9, textColor=WHITE),
        "callout": ParagraphStyle("Callout", parent=base["BodyText"], fontName="CaseSans", fontSize=9.2, leading=13, textColor=NAVY),
        "tile_num": ParagraphStyle("TileNum", parent=base["Normal"], fontName="CaseSans-Bold", fontSize=16, leading=18, textColor=NAVY, alignment=TA_CENTER),
        "tile_label": ParagraphStyle("TileLabel", parent=base["Normal"], fontName="CaseSans", fontSize=7.5, leading=9, textColor=MUTED, alignment=TA_CENTER),
        "center": ParagraphStyle("Center", parent=base["Normal"], fontName="CaseSans", fontSize=8, leading=10, textColor=INK, alignment=TA_CENTER),
    }


def para(text: str, style: ParagraphStyle) -> Paragraph:
    return Paragraph(text, style)


def make_table(rows: list[list[Any]], widths: list[float], header: bool = True, font_size: float = 7.8) -> Table:
    cell_style = ParagraphStyle(
        f"TableCell{font_size}", fontName="CaseSans", fontSize=font_size,
        leading=font_size + 2, textColor=INK,
    )
    normalized_rows = [
        [para(str(cell), cell_style) if isinstance(cell, str) else cell for cell in row]
        for row in rows
    ]
    table = Table(normalized_rows, colWidths=widths, hAlign="LEFT", repeatRows=1 if header else 0)
    commands = [
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("GRID", (0, 0), (-1, -1), 0.35, LINE),
        ("BACKGROUND", (0, 0), (-1, -1), WHITE),
        ("TEXTCOLOR", (0, 0), (-1, -1), INK),
        ("FONTSIZE", (0, 0), (-1, -1), font_size),
    ]
    if header:
        commands += [("BACKGROUND", (0, 0), (-1, 0), NAVY), ("TEXTCOLOR", (0, 0), (-1, 0), WHITE)]
        if len(rows) > 1:
            commands += [("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, PALE_BLUE])]
    table.setStyle(TableStyle(commands))
    return table


def callout(text: str, styles: dict[str, ParagraphStyle], background: colors.Color = PALE) -> Table:
    table = Table([[para(text, styles["callout"])]], colWidths=[170 * mm])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), background),
        ("BOX", (0, 0), (-1, -1), 0.6, LINE),
        ("LINEBEFORE", (0, 0), (0, 0), 3, TEAL),
        ("LEFTPADDING", (0, 0), (-1, -1), 9),
        ("RIGHTPADDING", (0, 0), (-1, -1), 9),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
    ]))
    return table


def page_header_footer(canvas: Any, doc: Any) -> None:
    canvas.saveState()
    width, height = A4
    page = canvas.getPageNumber()
    canvas.setFillColor(NAVY)
    canvas.rect(0, height - 8 * mm, width, 8 * mm, fill=1, stroke=0)
    canvas.setFillColor(WHITE)
    canvas.setFont("CaseSans-Bold", 7)
    canvas.drawString(20 * mm, height - 5.3 * mm, "CGPRR  /  AI DEVELOPER CASE")
    canvas.setFillColor(MUTED)
    canvas.setStrokeColor(LINE)
    canvas.setLineWidth(0.5)
    canvas.line(20 * mm, 15 * mm, width - 20 * mm, 15 * mm)
    canvas.setFont("CaseSans", 7)
    canvas.drawString(20 * mm, 10.5 * mm, "Constructed case data unless stated | 26 November 2026")
    canvas.drawRightString(width - 20 * mm, 10.5 * mm, f"{page} / 6")
    canvas.restoreState()


def build(output: Path) -> None:
    metrics = read_json(ROOT / "build" / "metrics.json")
    capacity = read_json(ROOT / "build" / "capacity.json")
    styles = setup_styles()
    m = metrics["metrics"]
    tco = capacity["tco"]
    assumptions = capacity["assumptions"]
    kv = capacity["kv"]
    serving = capacity["serving"]
    hirrx = capacity["hirrx"]
    spare = capacity["spare"]
    by_key = {(row["model"], row["kv"]): row for row in kv}
    m_cards = {
        row["scenario"]: row for row in serving
        if row["model"] == "M" and row["lever"]
    }

    doc = SimpleDocTemplate(
        str(output), pagesize=A4, rightMargin=20 * mm, leftMargin=20 * mm,
        topMargin=15 * mm, bottomMargin=20 * mm, title="CGPRR AI Developer Case — Design Note",
        author="Karthik Tatineni", subject="Private AI platform design and capacity analysis",
    )
    story: list[Any] = []

    # Page 1 — Executive summary
    story += [
        Spacer(1, 4 * mm),
        para("SYSTEMS CASE  /  KOLKATA", styles["kicker"]),
        para("A private, source-first platform", styles["title"]),
        para("Design note for counselling questions and structured resume matching | 26 November 2026", styles["subtitle"]),
        para("EXECUTIVE SUMMARY", styles["h2"]),
        para(
            "Keep counselling fees, bonds and seats in a reviewed, source-linked fact store. "
            "Use a model to interpret a question and explain verified records; it must not create official figures. "
            "Start with synthetic testing. A live pilot should follow only after the quality, load, privacy and fairness gates pass.",
            styles["body"],
        ),
        callout(
            "<b>Recommendation.</b> Pilot Model M (14B, 4-bit) as the answer model with Model S (8B, 4-bit) as a request router, "
            "subject to local benchmarks and co-residency tests. The proposed product keeps personal information in a controlled "
            "environment, refuses when evidence is missing, and sends uncertain cases to counsellors.",
            styles,
        ),
        Spacer(1, 4 * mm),
        para("THE DECISION IN FOUR NUMBERS", styles["kicker"]),
    ]
    tile_data = [
        [para(pct(metric(metrics, "recall@5")), styles["tile_num"]),
         para(pct(metric(metrics, "numeric_faithfulness_guard_on"), 0), styles["tile_num"]),
         para(f"{capacity['worst_hour']['result']['rps']:.2f}", styles["tile_num"]),
         para(lakh(tco["onprem_1"]), styles["tile_num"])],
        [para("Answerable synthetic questions with expected source in top five", styles["tile_label"]),
         para("of cited numeric claims pass the guard on the synthetic set (not a general guarantee)", styles["tile_label"]),
         para("Estimated result-day requests per second", styles["tile_label"]),
         para("Estimated three-year cost; one on-prem GPU", styles["tile_label"])],
    ]
    tile_table = Table(tile_data, colWidths=[42.5 * mm] * 4, rowHeights=[13 * mm, 18 * mm])
    tile_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), PALE_BLUE),
        ("GRID", (0, 0), (-1, -1), 0.5, WHITE),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]))
    story += [
        tile_table,
        Spacer(1, 3 * mm),
        para("WHAT PART E BUILDS — AND WHAT IT DOES NOT", styles["h2"]),
    ]
    boundary = [
        [para("<b>Implemented in Part E</b>", styles["table_bold"]),
         para("<b>Proposed for a production system</b>", styles["table_bold"])],
        [para("Synthetic JSONL; BM25 plus character n-gram TF-IDF/SVD fusion; state/session filters; numeric guard; 30-profile × 5-job matcher; fairness report.", styles["small"]),
         para("OCR and PDF/table ingestion; reviewed source/version lifecycle; deletion controls; model serving; monitoring, load tests and operating runbooks.", styles["small"])],
    ]
    bt = Table(boundary, colWidths=[85 * mm, 85 * mm])
    bt.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), PALE),
        ("BACKGROUND", (1, 0), (1, -1), PALE_BLUE),
        ("BOX", (0, 0), (-1, -1), 0.5, LINE),
        ("INNERGRID", (0, 0), (-1, -1), 0.4, LINE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story += [
        bt,
        Spacer(1, 3 * mm),
        para(
            f"The case pilot reports Model M at 72% and Model L at 81% on 300 questions, with known retrieval faults. "
            f"This prototype's measured recall@5 is {pct(metric(metrics, 'recall@5'))}; refusal accuracy is "
            f"{pct(metric(metrics, 'refusal_accuracy'))}. Neither result is production evidence. "
            "The result-day estimate exceeds one- and two-GPU capacity; use a waiting room, cached answers and direct fact lookup until a load test supports a larger plan.",
            styles["small"],
        ),
        para(
            "<b>G2 — One correction for the founder:</b> the one-GPU launch assumption is not supported for result day; the modeled load is 4.17 Model M card-equivalents at the 70% target. I would explain the gap plainly, use a queued/cached/fact-lookup fallback and defer a second-GPU purchase until measured load testing. <b>Decision:</b> approve a source-first scope and two counsellors to label questions; keep personal data inside the controlled environment.",
            styles["small"],
        ),
        PageBreak(),
    ]

    # Page 2 — Capacity
    story += [
        para("PART B  /  CAPACITY AND MODEL CHOICE", styles["kicker"]),
        para("Memory, traffic and serving load", styles["h1"]),
        para(
            f"Memory estimates assume a {assumptions['vram_gb']:.0f} GB card with {pct(assumptions['overhead'],0)} reserved for runtime. "
            "The sequence counts below use 4-bit model weights and a 3,500-token context; other models sharing the card are excluded.",
            styles["body"],
        ),
    ]
    rows = [[para(x, styles["table_head"]) for x in ["Model / KV cache", "Bytes per token", "GB per sequence", "Estimated sequences"]]]
    for key, label in [(("L", "16-bit KV"), "L / 16-bit"), (("L", "8-bit KV"), "L / 8-bit"),
                       (("XL", "16-bit KV"), "XL / 16-bit"), (("XL", "8-bit KV"), "XL / 8-bit")]:
        item = by_key[key]
        rows.append([para(label, styles["table_bold"]), f"{item['kv_per_tok_B']:,}", f"{item['seq_gb']:.3f}", str(item["n_seq"])])
    story += [make_table(rows, [48 * mm, 36 * mm, 36 * mm, 50 * mm]), Spacer(1, 3 * mm)]
    story += [
        para("Estimated busiest-hour demand", styles["h2"]),
    ]
    demand_rows = [[para(x, styles["table_head"]) for x in ["Period", "Requests/s", "Input tokens/s", "Output tokens/s", "Model M cards @ 70%"]]]
    for sc, label in [("normal", "Normal"), ("season", "Season"), ("result", "Result day")]:
        d = capacity["worst_hour"][sc]
        demand_rows.append([label, f"{d['rps']:.2f}", f"{d['prompt_tps']:,.0f}", f"{d['out_tps']:,.0f}", f"{m_cards[sc]['cards_at_target']:.2f}"])
    story += [make_table(demand_rows, [34 * mm, 31 * mm, 36 * mm, 36 * mm, 33 * mm]), Spacer(1, 3 * mm)]
    story += [
        para(
            f"The result-day estimate is {capacity['worst_hour']['result']['rps']:.2f} requests/s, or "
            f"{m_cards['result']['cards_at_target']:.2f} Model M card-equivalents at the 70% planning limit. "
            "One card and two cards both fall short. These are arithmetic estimates, not a GPU benchmark or measured latency.",
            styles["body"],
        ),
        para("Serving estimate and limits", styles["h2"]),
        para(
            f"Model M's assumed 80 TFLOP/s sustained prefill gives an estimated batch of {m_cards['season']['batch']} and "
            f"{m_cards['season']['t_gpu']:.3f} GPU-seconds per LLM request after the modeled context diet. "
            f"The calculation targets a {assumptions['latency_budget_s']:.1f}-second model service budget inside a 9-second full-answer target. "
            "It does not include a measured queue, all-model co-residency, disk I/O or production overhead. Benchmark with the chosen engine and real prompt distributions before committing to p95.",
            styles["body"],
        ),
        para("Resume-processing batch", styles["h2"]),
        para(
            f"The model estimates {hirrx['total_h']:.2f} GPU-hours for the backlog and {hirrx['ocr_cpu_h']:.2f} CPU-hours to recognize "
            f"{hirrx['scanned']:,} scanned pages. Encoder throughput, reranking and OCR rates are assumptions. "
            "Schedule two overnight windows and return the chat model by 6:45 AM; measure all models together before buying hardware.",
            styles["body"],
        ),
        PageBreak(),
    ]

    # Page 3 — Retrieval and quality
    story += [
        para("PART C  /  GROUNDED ANSWERS", styles["kicker"]),
        para("Find the right record, then check every number", styles["h1"]),
        para(
            "Store each fee, bond or seat figure with its source, page, date, state, college, quota and session. A counsellor reviews "
            "extracted numbers before publication. Search only records matching the requested entity and session; a conflicting or "
            "missing source leads to a clarification or refusal.",
            styles["body"],
        ),
    ]
    steps = [
        [para("<b>1  Retrieve</b>", styles["table_bold"]), para("<b>2  Verify</b>", styles["table_bold"]), para("<b>3  Respond</b>", styles["table_bold"])],
        [para("Apply state, college, quota and session filters; combine BM25 and character n-gram TF-IDF/SVD rankings with reciprocal-rank fusion.", styles["small"]),
         para("Check citations and validate numeric claims against the cited record and labelled field.", styles["small"]),
         para("Return the source and session, or refuse and route the question to a counsellor.", styles["small"])],
    ]
    st = Table(steps, colWidths=[56.7 * mm] * 3)
    st.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), PALE_BLUE),
        ("GRID", (0, 0), (-1, -1), 0.5, WHITE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    roman_rows = [
        [para(x, styles["table_head"]) for x in ["Approach", "Expected recall@5", "Latency / trade-off"]],
        ["Current: BM25 + character n-gram TF-IDF/SVD fusion", "Baseline; strong lexical overlap, but spelling variants can still miss.", "Low CPU cost; measured prototype baseline."],
        ["Roman-script normalization before hybrid search", "Likely helps Hindi/Bengali transliteration variants; test ambiguous spellings.", "Small CPU normalization cost."],
        ["Multilingual dense embeddings + cross-encoder reranker", "Likely improves semantic and code-mixed recall; verify on labelled data.", "More memory and per-query compute; higher latency."],
    ]
    roman_table = make_table(roman_rows, [52 * mm, 65 * mm, 53 * mm], font_size=6.5)
    roman_table.setStyle(TableStyle([
        ("TOPPADDING", (0, 0), (-1, -1), 2.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
    ]))
    story += [
        st,
        Spacer(1, 2 * mm),
        para("C2 / Roman-script options (qualitative expectations)", styles["h2"]),
        roman_table,
        para("These are hypotheses, not a paired benchmark. The prototype's 1.000 recall is measured only on its synthetic test set and does not show that one approach beats another.", styles["tiny"]),
        Spacer(1, 2 * mm),
        para("What the 40-question run measured", styles["h2"]),
    ]
    metric_rows = [
        [para(x, styles["table_head"]) for x in ["Measure", "Observed", "What it means here"]],
        ["Recall@5", f"{metric(metrics, 'recall@5'):.3f}", "Expected source appears in the first five results on answerable questions with gold sources."],
        ["MRR", f"{metric(metrics, 'MRR'):.3f}", "Average reciprocal rank of the first expected source."],
        ["Citation precision", f"{metric(metrics, 'citation_precision'):.3f}", f"{metrics['citation_count']} emitted citations matched the expected source."],
        ["Numeric faithfulness", f"{metric(metrics, 'numeric_faithfulness_guard_off'):.3f} raw / {metric(metrics, 'numeric_faithfulness_guard_on'):.3f} guarded", f"Guard comparison across {metrics['guard_off_count']} raw and {metrics['guard_on_count']} cited guarded outputs."],
        ["Refusal accuracy", f"{metric(metrics, 'refusal_accuracy'):.3f}", "Binary agreement with the answerable/unanswerable labels on this small set."],
    ]
    story += [make_table(metric_rows, [36 * mm, 43 * mm, 91 * mm], font_size=7.2)]
    primary = metrics["primary_subgroups"]
    stress = metrics["stress"]["subgroups"]
    primary_text = "; ".join(f"{lang} n={v['n']} {v['recall@5']:.3f}" for lang, v in sorted(primary.items()))
    stress_text = "; ".join(f"{lang} n={v['n']} {v['recall@5']:.3f}" for lang, v in sorted(stress.items()))
    story += [Spacer(1, 2 * mm), para("Recall by language (small synthetic samples)", styles["h2"]),
              para(f"Primary: {primary_text}. Stress: {stress_text}.", styles["small"])]
    story += [
        Spacer(1, 3 * mm),
        para(
            "The set is small and synthetic. Citation precision checks document IDs against the expected IDs; it does not prove that every sentence is supported. "
            "The numeric faithfulness score is computed only on outputs with citations. A score of 1.000 on this set is not a general guarantee.",
            styles["small"],
        ),
        para("Known limitation and release test", styles["h2"]),
        para(
            "The demo refuses a hostel-fee change: it finds both source values but provenance-carrying subtraction is not implemented. Before a pilot, two counsellors "
            "should label at least 500 questions. Gates: 90% overall recall@5, 85% Roman Hindi/Bengali, 98% citation precision, 100% numeric support, 95% refusal "
            "accuracy, no stale-session citations and p95 within target.",
            styles["small"],
        ),
        para(
            "The prototype uses character n-gram TF-IDF/SVD and deterministic extraction; OCR, source approval and version retirement are not implemented.",
            styles["small"],
        ),
        para("C4 / Do not guess when evidence is missing", styles["h2"]),
        para(
            "Do not give a “closest” guess when a source is missing or uncertain. A wrong figure can prompt a family to pay, borrow or reject a valid option. "
            "In Incident 1, the Haryana bond source says INR 10 lakh, while the answer gives INR 5 lakh from another state. The INR 5 lakh gap is potential "
            "decision exposure, not a reported loss. NEET.info’s response cost is not supplied. For illustration, assume four staff hours to verify the source, "
            "contact the family, correct the answer and log the incident. Using the case’s INR 55,000 monthly junior salary and an assumed 173 work hours/month, "
            "direct staff time costs about INR 1,272. This excludes counsel, refunds, lost trust and business; the case does not price them. Guessing hides "
            "uncertainty and could trigger costly action immediately. Verify state, college, quota and session; cite only a matching source, otherwise refuse or "
            "route to a counsellor.",
            styles["small"],
        ),
        PageBreak(),
    ]

    # Page 4 — Matcher and fairness
    story += [
        para("PART D  /  STRUCTURED RESUME MATCHING", styles["kicker"]),
        para("Rank on evidence and keep a human in control", styles["h1"]),
        para(
            "The prototype consumes structured synthetic JSON. It does not parse resumes, run OCR or extract requirements from documents. "
            "Eligibility is a simulated field for this demonstration, not an NMC norm or legal interpretation. A reviewer should see matched evidence, "
            "the simulated eligibility state and a reason for every decision.",
            styles["body"],
        ),
        para("Fairness check on the synthetic cohort", styles["h2"]),
    ]
    fairness_file = ROOT / "build" / "fairness.json"
    fairness = json.loads(fairness_file.read_text(encoding="utf-8")) if fairness_file.exists() else {}
    if fairness:
        rates = fairness["selection_rates"]
        impact = fairness["impact_ratio"]
        delta = fairness["maternity_score_delta"]
        fair_rows = [
            [para(x, styles["table_head"]) for x in ["Diagnostic", "Observed", "Interpretation"]],
            ["Group A vs B top-10 rate", f"{pct(rates['A'])} vs {pct(rates['B'])}", "Macro-average across five synthetic jobs; not causal evidence."],
            ["Impact ratio", f"{impact:.3f}", "Below the proposed 0.80 review screen; inspect per-job results."],
            ["Maternity-gap score delta", f"{delta:.1f}", "Must remain exactly 0.0; unit test checks that gap length is excluded."],
            ["College-tier selection rate", f"{pct(fairness['college_tier_rates']['top'])} top / {pct(fairness['college_tier_rates']['other'])} other", "A small diagnostic, not proof of parity or discrimination."],
            ["Jobs evaluated", str(fairness.get("jobs_evaluated", 1)), "One ranking per synthetic job; group labels do not enter the score."],
        ]
        story += [make_table(fair_rows, [48 * mm, 47 * mm, 75 * mm], font_size=7.2)]
    else:
        story += [callout("Fairness output is not present in build/fairness.json. The report does not invent a value; regenerate the demo and fairness output.", styles, PALE_BLUE)]
    story += [
        para("D2 / Case disparity and two fixes", styles["h2"]),
        para(
            "Case Exhibit 4 shows women at 27% of the top 10 versus 41% of the pool (0.66 representation ratio), and top-college candidates at 58% versus 19% (3.05×). These are exposure differences, not proof of cause. <b>Fix 1:</b> exclude college prestige and gap duration; score verified, job-related skills, eligibility and experience. <b>Fix 2:</b> have recruiters review job-by-job top-10 false negatives, then recalibrate the job criteria. Keep group labels out of ranking; use restricted audit data only where lawful, and investigate any selection-rate ratio below the proposed 0.80 review screen.",
            styles["small"],
        ),
    ]
    story += [
        Spacer(1, 3 * mm),
        para("Controls for a real review process", styles["h2"]),
        para(
            "Do not use name, gender, college prestige or time away from work as ranking signals. Keep the fair score separate from audit-only attributes. "
            "A human reviewer records overrides and reasons. If lawful audit attributes are used, restrict access and obtain counsel approval.",
            styles["body"],
        ),
        para("Privacy and deletion design", styles["h2"]),
        para(
            "For a future system, locate a candidate by ID across original files, extracted fields, embeddings, indexes, caches, logs and backups. "
            "Correct inaccurate fields; erase active derived records where required; tombstone index IDs; invalidate caches; and verify rebuild and deletion. "
            "The prototype has no resume parser, persistent vector index, access-control service or deletion workflow.",
            styles["body"],
        ),
        callout(
            "<b>Human decision remains essential.</b> Thirty fictional profiles across five example jobs are too small to validate a hiring tool. "
            "The report is a diagnostic for the synthetic fixture, not evidence of fairness in actual hiring.",
            styles,
            PALE_BLUE,
        ),
        Spacer(1, 3 * mm),
        para("Incident response", styles["h2"]),
        para(
            "Pause a disputed adverse explanation, preserve a controlled audit record, give the candidate a human review path, correct inaccurate input and "
            "apply the approved retention/deletion process. Do not promise instant removal from immutable backups without checking the system design.",
            styles["small"],
        ),
        PageBreak(),
    ]

    # Page 5 — Costs
    story += [
        para("PART F  /  BUILD OR BUY", styles["kicker"]),
        para("Three-year cost and spare capacity", styles["h1"]),
        para(
            f"Estimated workload: {tco['chats_yr']/1_000_000:.2f} million chats per year (about {3*tco['chats_yr']/1_000_000:.2f} million over three years). "
            "All cost outputs are estimates from the case inputs and declared assumptions, not vendor quotes.",
            styles["body"],
        ),
    ]
    cost_rows = [
        [para(x, styles["table_head"]) for x in ["Option / measure", "Estimated cost", "Basis"]],
        ["On-prem, one GPU", lakh(tco["onprem_1"]), "Workstation, power/cooling, reserve and staffing."],
        ["On-prem, two GPUs", lakh(tco["onprem_2"]), "Adds second GPU, replacement reserve and power."],
        ["Cloud, raw workload", lakh(tco["cloud_total"]), "API tokens plus modeled cloud staffing."],
        ["Cloud, with modeled levers", lakh(tco["cloud_total_lever"]), "Caching, direct lookup, shorter context and modeled staffing reduction."],
        ["Cloud service / 1,000 chats", inr(tco["cloud_per_1k_chats"]), "Raw model-service tokens only; no staffing."],
        ["Cloud service with levers / 1,000 chats", inr(tco["cloud_per_chat_lever"] * 1000), "Modeled cache, lookup and shorter context; no staffing."],
        ["Cloud all-in / 1,000 chats", f"₹{tco['cloud_allin_per_1k_chats']['raw']:,.2f} raw / ₹{tco['cloud_allin_per_1k_chats']['with_levers']:,.2f} with levers", "90% of three-year cloud TCO allocated to chat."],
        ["On-prem / 1,000 chats", f"₹{tco['cost_per_1k_chats_onprem']:,.2f} one GPU / ₹{tco['cost_per_1k_chats_onprem_2gpu']:,.2f} two GPUs", "90% of the corresponding three-year TCO allocated to chat."],
        ["On-prem hardware-only / 1,000 chats", f"₹{tco['onprem_hw_per_1k']:,.2f}", "One-GPU estimate; UPS, upkeep, energy and reserve; workstation purchase excluded."],
        ["Break-even monthly chats", f"{tco['breakeven_chats_month']:,.0f} raw / {tco['breakeven_excl_sunk']:,.0f} excluding workstation / {tco['breakeven_levers']:,.0f} vs levers", "Full hardware, ex-workstation, and cloud-lever bases respectively."],
    ]
    story += [make_table(cost_rows, [47 * mm, 59 * mm, 64 * mm], font_size=6.8), Spacer(1, 1.5 * mm)]
    resume_rows = [
        [para(x, styles["table_head"]) for x in ["Resume cost basis (INR / resume)", "On-prem 1 GPU", "On-prem 2 GPUs", "Cloud raw", "Cloud with levers"]],
        ["Fully allocated", *[f"₹{tco['cost_per_resume_fully_allocated'][k]:.3f}" for k in ["onprem_1_gpu", "onprem_2_gpu", "cloud_raw", "cloud_with_levers"]]],
        ["Direct marginal", *[f"₹{tco['cost_per_resume_direct_marginal'][k]:.4f}" for k in ["onprem_1_gpu", "onprem_2_gpu", "cloud_raw", "cloud_with_levers"]]],
    ]
    story += [make_table(resume_rows, [47 * mm, 30.75 * mm, 30.75 * mm, 30.75 * mm, 30.75 * mm], font_size=6.6), Spacer(1, 1.5 * mm)]
    story += [
        para(
            f"Both resume rows use {tco['resume_units_3y']:,} backlog-plus-three-year resumes. Fully allocated assigns 10% of each option's cost to Hirrx; "
            "direct marginal includes only resume API tokens or estimated on-prem electricity for Hirrx GPU-hours.",
            styles["small"],
        ),
        para("Cost interpretation", styles["h2"]),
        para(
            f"Cloud with levers {lakh(tco['cloud_total_lever'])} vs on-prem {lakh(tco['onprem_1'])}. "
            "On-prem is not always cheaper. Data control, service ownership and operating readiness matter alongside price. "
            f"The raw result-day token estimate is {inr(tco['result_day_cloud_inr'])}; it is not an approved data path or a vendor quote.",
            styles["body"],
        ),
        para("Spare GPU estimate", styles["h2"]),
        para(
            f"The current overnight model estimates {spare['spare_h']:,.0f} unused hours/year after the modeled batch and handover, "
            f"with gross rental revenue of {inr(spare['revenue'])} at INR {spare['price']:.0f}/GPU-hour and "
            f"{pct(spare['occupancy'],0)} occupancy. Recommendation: do not rent. The decision is driven by data isolation and security; "
            "separate software processes do not isolate unrelated student or doctor data.",
            styles["body"],
        ),
        callout(
            "Buy a second GPU only if the week-11 season load test shows the measured queue, latency and utilization need it. "
            "Two GPUs still do not meet the modeled result-day estimate at 70% utilization.",
            styles,
        ),
        PageBreak(),
    ]

    # Page 6 — Delivery and assumptions
    story += [
        para("PART G  /  DELIVERY PLAN", styles["kicker"]),
        para("Fourteen milestones to a staged pilot", styles["h1"]),
        para("The target date is 15 March 2027, subject to the exit checks below. Weeks 1–14 describe work packages; the final milestone spans two calendar weeks.", styles["body"]),
    ]
    milestones = [
        ("1", "1–7 Dec", "Scope, data map, fact schema and source owners"),
        ("2", "8–14 Dec", "OCR/table QA and retention design"),
        ("3", "15–21 Dec", "Versioned fact store and hard metadata filters"),
        ("4", "22–28 Dec", "Roman-script normalization and hybrid retrieval"),
        ("5", "29 Dec–4 Jan", "First 200 gold questions; citation/numeric tests"),
        ("6", "5–11 Jan", "Refusal, escalation and answer workflow"),
        ("7", "12–18 Jan", "Structured Hirrx matching; simulated rules labelled"),
        ("8", "19–25 Jan", "Fairness, maternity invariant and deletion design"),
        ("9", "26 Jan–1 Feb", "Integrated local inference and evaluation"),
        ("10", "2–8 Feb", "Traffic replay, p95 and GPU memory test"),
        ("11", "9–15 Feb", "Season load test; second-GPU decision"),
        ("12", "16–22 Feb", "Security, counsel review and incident drill"),
        ("13", "23 Feb–1 Mar", "500-question set and pilot rehearsal"),
        ("14", "2–15 Mar", "Canary, monitoring, rollback and staged launch"),
    ]
    ms_rows = [[para(x, styles["table_head"]) for x in ["Week", "Dates", "Milestone / exit evidence"]]]
    ms_rows += [[w, dates, action] for w, dates, action in milestones]
    story += [make_table(ms_rows, [15 * mm, 39 * mm, 116 * mm], font_size=7.0), Spacer(1, 2 * mm)]
    story += [
        para("F3 / Three biggest risks", styles["h2"]),
        para(
            "1. Stale or mis-scoped fee/bond sources — counsellor approval, session hard-filters and a source-retirement audit. "
            "2. Result-day overload — replay peak traffic and use a queue, cache and fact-lookup fallback; do not launch if p95 fails. "
            "3. Privacy or ranking harm — rehearse deletion and access controls, review per-job fairness and pause unresolved adverse cases.",
            styles["tiny"],
        ),
        para("Go / no-go", styles["h2"]),
        para(
            "Proceed only if the reviewed gold set meets the page 3 quality gates, no stale-session citations appear, p95 targets pass under replay, "
            "deletion/recovery drills pass and two counsellors sign off. Otherwise delay or offer lookup-only service.",
            styles["small"],
        ),
        para("Legal status and counsel review", styles["h2"]),
        para(
            "As checked against official notifications on 26 November 2026, the DPDP Act, 2023 and DPDP Rules, 2025 have staged commencement. "
            "The scheduled 18-month provisions begin 13 May 2027, after the proposed 15 March pilot; specified provisions and rules commence earlier. "
            "This is a date/schedule summary, not legal advice or a determination of applicability. Counsel should verify operative provisions, role, "
            "lawful basis, notice, retention exceptions, rights workflow, grievance timelines, children, breach handling and cross-border requirements.",
            styles["small"],
        ),
        para("Assumptions and limits", styles["h2"]),
        para(
            "All institutions, people, records and incidents in the case are constructed. The Part E dataset is synthetic. Capacity and cost figures use "
            "case inputs plus assumptions for peak-hour shape, cache/lookup rates, sustained prefill, decoder throughput, co-residency, energy/cooling, "
            "replacement reserve and staffing. The 90/10 chat/Hirrx allocation is an accounting assumption. Staffing cost uses expected annual CTC of INR 10 lakh/year. "
            "No GPU, p95, OCR, hiring or production system benchmark is claimed.",
            styles["tiny"],
        ),
        para(
            "Sources: case exhibits; India Code, Digital Personal Data Protection Act, 2023; MeitY G.S.R. 843(E) and 846(E), 13 November 2025; "
            "NVIDIA MIG supported GPU list. Verify current text with counsel and the hardware vendor before deployment.",
            styles["tiny"],
        ),
    ]

    doc.build(story, onFirstPage=page_header_footer, onLaterPages=page_header_footer)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "CGPRR_Design_Note.pdf")
    args = parser.parse_args()
    build(args.output.resolve())
    print(f"Wrote {args.output.resolve()}")


if __name__ == "__main__":
    main()
