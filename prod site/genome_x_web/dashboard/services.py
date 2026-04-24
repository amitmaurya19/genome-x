from __future__ import annotations

import csv
import io
import importlib.util
import sys
from functools import lru_cache
from pathlib import Path
from typing import Iterable

from django.conf import settings

from .models import AnalysisRun, GuideCandidate

DNA_WEIGHTS = {"A": 313.2, "T": 304.2, "G": 329.2, "C": 289.2}
DNA_MAPPING = {"A": 1, "T": 2, "G": 3, "C": 4}
QUALIFIED_EFFICIENCY_THRESHOLD = 0.8
GC_OPTIMAL_MIN = 40.0
GC_OPTIMAL_MAX = 60.0


class AnalysisError(Exception):
    """Raised when a FASTA submission cannot be analyzed safely."""


def calculate_gc(seq: str) -> float:
    return round(((seq.count("G") + seq.count("C")) / len(seq)) * 100, 2) if seq else 0.0


def get_molecular_weight(seq: str) -> float:
    return round(sum(DNA_WEIGHTS.get(base, 0) for base in seq), 2)


def longest_homopolymer(seq: str) -> int:
    max_run = 0
    current_run = 0
    previous_base = None

    for base in seq:
        if base == previous_base:
            current_run += 1
        else:
            current_run = 1
            previous_base = base
        max_run = max(max_run, current_run)

    return max_run


def encode_sequence(seq_list: Iterable[str]) -> list[list[float]]:
    features = []
    for seq in seq_list:
        numeric_seq = [DNA_MAPPING.get(base, 0) for base in seq]
        features.append([calculate_gc(seq), get_molecular_weight(seq)] + numeric_seq)
    return features


@lru_cache(maxsize=1)
def load_model_feature_module():
    model_dir = Path(settings.BASE_DIR).parents[1] / "model"
    feature_path = model_dir / "feature_engineering.py"
    if not feature_path.exists():
        raise AnalysisError("Advanced feature engineering module is missing from the model directory.")

    if str(model_dir) not in sys.path:
        sys.path.insert(0, str(model_dir))

    spec = importlib.util.spec_from_file_location("genome_x_model_features", feature_path)
    if spec is None or spec.loader is None:
        raise AnalysisError("Could not load the advanced feature engineering module.")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@lru_cache(maxsize=1)
def load_model():
    try:
        import joblib
    except ModuleNotFoundError as exc:
        raise AnalysisError("The 'joblib' package is not installed. Install project requirements to enable model inference.") from exc

    model_path = Path(settings.BASE_DIR) / "genome_x_xgboost.model"
    if not model_path.exists():
        raise AnalysisError("Model file is missing. Add 'genome_x_xgboost.model' to the project root.")
    return joblib.load(model_path)


def parse_fasta(uploaded_file) -> list[dict[str, str]]:
    try:
        content = uploaded_file.read().decode("utf-8")
    except UnicodeDecodeError as exc:
        raise AnalysisError("The uploaded file is not valid UTF-8 text.") from exc
    finally:
        uploaded_file.seek(0)

    records = []
    current_id = None
    sequence_lines: list[str] = []

    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if current_id:
                records.append({"id": current_id, "seq": "".join(sequence_lines).upper()})
            current_id = line[1:].strip() or f"record-{len(records) + 1}"
            sequence_lines = []
        else:
            sequence_lines.append(line)

    if current_id:
        records.append({"id": current_id, "seq": "".join(sequence_lines).upper()})

    if not records:
        raise AnalysisError("No FASTA records were detected. Check the header and sequence formatting.")
    return records


def build_candidate_rows(records: list[dict[str, str]]) -> list[dict[str, object]]:
    candidates: list[dict[str, object]] = []
    invalid_bases = set()

    for record in records:
        sequence = record["seq"]
        invalid_bases.update({base for base in sequence if base not in {"A", "T", "G", "C", "N"}})
        for index in range(len(sequence) - 22):
            guide = sequence[index:index + 20]
            pam = sequence[index + 20:index + 23]
            if "N" in guide or len(guide) < 20:
                continue
            if pam.endswith("GG"):
                candidates.append(
                    {
                        "source_record": record["id"],
                        "position": index + 1,
                        "seq": guide,
                        "pam": pam,
                    }
                )

    if invalid_bases:
        invalid = ", ".join(sorted(invalid_bases))
        raise AnalysisError(f"Unsupported nucleotide symbols found: {invalid}. Use A, T, G, C, or N.")

    if not candidates:
        raise AnalysisError("No SpCas9-compatible targets were found. This workflow looks for 20 nt guides with NGG PAMs.")

    return candidates


def compute_specificity_score(gc_content: float, pam: str) -> float:
    gc_penalty = abs(gc_content - 50) * 1.6
    pam_bonus = 8 if pam == "TGG" else 6 if pam.endswith("GG") else 0
    return round(max(0.0, min(100.0, 92 - gc_penalty + pam_bonus)), 2)


def classify_risk(predicted_efficiency: float, gc_content: float, specificity_score: float) -> tuple[str, str]:
    if predicted_efficiency >= 0.88 and 42 <= gc_content <= 58 and specificity_score >= 82:
        return "Low", "High-confidence edit window with balanced thermodynamics."
    if predicted_efficiency >= 0.75 and 38 <= gc_content <= 62 and specificity_score >= 70:
        return "Moderate", "Promising candidate that still merits off-target validation."
    return "High", "Experimental-only candidate with elevated delivery or off-target risk."


def compute_composite_score(predicted_efficiency: float, gc_content: float, specificity_score: float) -> float:
    gc_alignment = max(0.0, 100 - abs(gc_content - 50) * 4)
    return round(
        (predicted_efficiency * 100 * 0.55) + (specificity_score * 0.3) + (gc_alignment * 0.15),
        2,
    )


def build_candidate_rationale(candidate: dict[str, object]) -> str:
    phrases = []
    efficiency = float(candidate["Predicted_Efficiency"])
    gc_content = float(candidate["GC_Content"])
    seed_gc = float(candidate["Seed_GC_Content"])
    pam = str(candidate["pam"])
    occurrence_count = int(candidate.get("Occurrence_Count", 1))
    homopolymer_run = int(candidate["Homopolymer_Run"])

    if efficiency >= 0.9:
        phrases.append(f"very high predicted editability ({efficiency:.3f})")
    elif efficiency >= 0.85:
        phrases.append(f"strong predicted editability ({efficiency:.3f})")
    else:
        phrases.append(f"moderate predicted editability ({efficiency:.3f})")

    if 45 <= gc_content <= 55:
        phrases.append(f"GC is centered at {gc_content:.1f}%")
    else:
        phrases.append(f"GC remains acceptable at {gc_content:.1f}%")

    if 45 <= seed_gc <= 65:
        phrases.append(f"seed-region GC is balanced at {seed_gc:.1f}%")
    else:
        phrases.append(f"seed-region GC is shifted to {seed_gc:.1f}%")

    if pam == "TGG":
        phrases.append("TGG PAM gives the strongest PAM context in this heuristic")
    elif pam.endswith("GG"):
        phrases.append(f"{pam} is a valid NGG PAM")

    if homopolymer_run <= 2:
        phrases.append("no long homopolymer run detected")
    elif homopolymer_run == 3:
        phrases.append("repeat burden is still manageable")
    else:
        phrases.append(f"contains a {homopolymer_run}-base repeat run")

    if occurrence_count == 1:
        phrases.append("guide appears once in this scan")
    else:
        phrases.append(f"guide appears {occurrence_count} times, so specificity is penalized")

    return "; ".join(phrases[:4]).capitalize() + "."


def enrich_candidates(candidates: list[dict[str, object]]) -> list[dict[str, object]]:
    model_artifact = load_model()
    if isinstance(model_artifact, dict) and "model" in model_artifact and "feature_columns" in model_artifact:
        feature_module = load_model_feature_module()
        features = feature_module.encode_sequence([candidate["seq"] for candidate in candidates])
        features = features.reindex(columns=model_artifact["feature_columns"], fill_value=0)
        predictions = model_artifact["model"].predict(features)
    else:
        predictions = model_artifact.predict(encode_sequence(candidate["seq"] for candidate in candidates))

    occurrence_counts = {}
    for candidate in candidates:
        sequence = candidate["seq"]
        occurrence_counts[sequence] = occurrence_counts.get(sequence, 0) + 1

    enriched = []
    for candidate, prediction in zip(candidates, predictions):
        gc_content = calculate_gc(candidate["seq"])
        seed_gc = calculate_gc(candidate["seq"][10:])
        specificity_score = compute_specificity_score(gc_content, candidate["pam"])
        multi_hit_penalty = min(18, max(0, occurrence_counts[candidate["seq"]] - 1) * 3)
        specificity_score = max(0.0, specificity_score - multi_hit_penalty)
        homopolymer_run = longest_homopolymer(candidate["seq"])
        risk_level, rationale = classify_risk(prediction, gc_content, specificity_score)
        composite_score = compute_composite_score(prediction, gc_content, specificity_score)

        enriched_candidate = {
            **candidate,
            "Predicted_Efficiency": float(prediction),
            "GC_Content": gc_content,
            "Seed_GC_Content": seed_gc,
            "Specificity_Score": round(specificity_score, 2),
            "Risk_Level": risk_level,
            "Rationale": rationale,
            "Composite_Score": composite_score,
            "Occurrence_Count": occurrence_counts[candidate["seq"]],
            "Homopolymer_Run": homopolymer_run,
        }
        enriched_candidate["Rationale"] = build_candidate_rationale(enriched_candidate)
        enriched.append(enriched_candidate)

    return sorted(
        enriched,
        key=lambda row: (
            -row["Composite_Score"],
            -row["Predicted_Efficiency"],
            row["Occurrence_Count"],
            -row["Specificity_Score"],
        ),
    )


def filter_qualified(candidates: list[dict[str, object]]) -> list[dict[str, object]]:
    return [
        candidate
        for candidate in candidates
        if candidate["Predicted_Efficiency"] >= QUALIFIED_EFFICIENCY_THRESHOLD
        and GC_OPTIMAL_MIN <= candidate["GC_Content"] <= GC_OPTIMAL_MAX
        and candidate["Risk_Level"] != "High"
    ]


def build_shortlist(candidates: list[dict[str, object]], limit: int = 12) -> list[dict[str, object]]:
    shortlist = []
    seen_sequences = set()

    for candidate in filter_qualified(candidates):
        if candidate["seq"] in seen_sequences:
            continue
        seen_sequences.add(candidate["seq"])
        shortlist.append(candidate)
        if len(shortlist) >= limit:
            break

    return shortlist


def summarize_run(candidates: list[dict[str, object]], filename: str, record_count: int) -> AnalysisRun:
    qualified = filter_qualified(candidates)

    analysis_run = AnalysisRun.objects.create(
        uploaded_filename=filename,
        record_count=record_count,
        candidate_count=len(candidates),
        qualified_count=len(qualified),
        mean_efficiency=round(sum(item["Predicted_Efficiency"] for item in candidates) / len(candidates), 4),
        top_efficiency=round(max(item["Predicted_Efficiency"] for item in candidates), 4),
        mean_gc_content=round(sum(item["GC_Content"] for item in candidates) / len(candidates), 2),
        status=AnalysisRun.STATUS_COMPLETED,
        notes="Automated SpCas9 candidate ranking completed successfully.",
    )

    shortlisted = qualified[:12]
    GuideCandidate.objects.bulk_create(
        [
            GuideCandidate(
                analysis_run=analysis_run,
                source_record=row["source_record"],
                rank=index + 1,
                position=int(row["position"]),
                sequence=row["seq"],
                pam=row["pam"],
                gc_content=float(row["GC_Content"]),
                predicted_efficiency=float(row["Predicted_Efficiency"]),
                composite_score=float(row["Composite_Score"]),
                specificity_score=float(row["Specificity_Score"]),
                risk_level=row["Risk_Level"],
                rationale=row["Rationale"],
            )
            for index, row in enumerate(shortlisted)
        ]
    )
    return analysis_run


def _fallback_chart_html(title: str, subtitle: str) -> str:
    return (
        f"<div class='chart-fallback'>"
        f"<strong>{title}</strong>"
        f"<p>{subtitle}</p>"
        f"</div>"
    )


def generate_charts(candidates: list[dict[str, object]], shortlist: list[dict[str, object]]) -> dict[str, str]:
    try:
        import plotly.graph_objects as go
        import plotly.io as pio
    except ModuleNotFoundError:
        return {
            "score_dist": _fallback_chart_html("Efficiency distribution unavailable", "Install Plotly to render interactive visual analytics."),
            "gc_scatter": _fallback_chart_html("GC stability map unavailable", "Candidate scoring still completed successfully without chart rendering."),
            "risk_breakdown": _fallback_chart_html("Risk portfolio unavailable", "Download the CSV export for the underlying values."),
        }

    efficiencies = [candidate["Predicted_Efficiency"] for candidate in candidates]
    mean_efficiency = sum(efficiencies) / len(efficiencies)

    fig_dist = go.Figure()
    fig_dist.add_trace(
        go.Histogram(
            x=efficiencies,
            nbinsx=20,
            marker_color="#1fc8a5",
            opacity=0.88,
            hovertemplate="Efficiency %{x:.3f}<br>Count %{y}<extra></extra>",
        )
    )
    fig_dist.add_vline(x=mean_efficiency, line_color="#8df2d1", line_dash="dash", annotation_text="mean")
    fig_dist.add_vline(x=QUALIFIED_EFFICIENCY_THRESHOLD, line_color="#f6b73c", line_dash="dot", annotation_text="shortlist threshold")
    fig_dist.update_layout(
        title="Editing Efficiency Distribution",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#d9e6f2",
        margin=dict(l=20, r=20, t=45, b=20),
        xaxis_title="Predicted efficiency",
        yaxis_title="Candidate count",
    )

    fig_scatter = go.Figure(
        data=[
            go.Histogram2d(
                x=[candidate["GC_Content"] for candidate in candidates],
                y=[candidate["Predicted_Efficiency"] for candidate in candidates],
                xbins=dict(start=20, end=80, size=5),
                ybins=dict(start=0.2, end=1.0, size=0.02),
                colorscale=[
                    [0.0, "rgba(24, 43, 60, 0.05)"],
                    [0.2, "rgba(39, 129, 189, 0.35)"],
                    [0.5, "rgba(46, 186, 148, 0.65)"],
                    [1.0, "rgba(141, 242, 209, 0.92)"],
                ],
                colorbar=dict(title="Count"),
                hovertemplate="GC %{x:.1f}%<br>Efficiency %{y:.2f}<br>Count %{z}<extra></extra>",
            )
        ]
    )
    fig_scatter.add_vrect(x0=40, x1=60, fillcolor="rgba(31, 200, 165, 0.12)", line_width=0)
    fig_scatter.add_trace(
        go.Scatter(
            x=[candidate["GC_Content"] for candidate in shortlist],
            y=[candidate["Predicted_Efficiency"] for candidate in shortlist],
            mode="markers",
            marker=dict(color="#ffffff", size=9, symbol="diamond-open"),
            name="Shortlisted guides",
            text=[candidate["seq"] for candidate in shortlist],
            customdata=[
                [candidate["pam"], candidate["Specificity_Score"], candidate["Occurrence_Count"]]
                for candidate in shortlist
            ],
            hovertemplate="Guide %{text}<br>PAM %{customdata[0]}<br>Specificity %{customdata[1]:.1f}<br>Occurrences %{customdata[2]}<extra></extra>",
        )
    )
    fig_scatter.update_layout(
        title="GC Stability Density Map",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#d9e6f2",
        margin=dict(l=20, r=20, t=45, b=20),
        xaxis_title="GC content (%)",
        yaxis_title="Predicted efficiency",
    )

    fig_risk = go.Figure(
        data=[
            go.Bar(
                x=[candidate["Composite_Score"] for candidate in shortlist[::-1]],
                y=[f"#{index + 1} {candidate['seq'][:8]}..." for index, candidate in enumerate(shortlist[::-1])],
                orientation="h",
                marker=dict(
                    color=[candidate["Predicted_Efficiency"] for candidate in shortlist[::-1]],
                    colorscale="Viridis",
                    line=dict(color="rgba(255,255,255,0.15)", width=1),
                ),
                customdata=[
                    [
                        candidate["seq"],
                        candidate["pam"],
                        candidate["Risk_Level"],
                        candidate["Rationale"],
                        candidate["Occurrence_Count"],
                    ]
                    for candidate in shortlist[::-1]
                ],
                hovertemplate="Guide %{customdata[0]}<br>PAM %{customdata[1]}<br>Risk %{customdata[2]}<br>Occurrences %{customdata[4]}<br>%{customdata[3]}<extra></extra>",
            )
        ]
    )
    fig_risk.update_layout(
        title="Shortlist Scorecard",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#d9e6f2",
        margin=dict(l=20, r=20, t=45, b=20),
        xaxis_title="Composite score",
        yaxis_title="Top unique guides",
    )

    return {
        "score_dist": pio.to_html(fig_dist, full_html=False, config={"displayModeBar": False, "responsive": True}),
        "gc_scatter": pio.to_html(fig_scatter, full_html=False, config={"displayModeBar": False, "responsive": True}),
        "risk_breakdown": pio.to_html(fig_risk, full_html=False, config={"displayModeBar": False, "responsive": True}),
    }


def build_csv(candidates: list[dict[str, object]]) -> str:
    fieldnames = [
        "source_record",
        "position",
        "seq",
        "pam",
        "Predicted_Efficiency",
        "GC_Content",
        "Seed_GC_Content",
        "Specificity_Score",
        "Occurrence_Count",
        "Risk_Level",
        "Rationale",
        "Composite_Score",
    ]
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fieldnames)
    writer.writeheader()
    for candidate in candidates:
        writer.writerow(
            {
                "source_record": candidate["source_record"],
                "position": candidate["position"],
                "seq": candidate["seq"],
                "pam": candidate["pam"],
                "Predicted_Efficiency": round(candidate["Predicted_Efficiency"], 4),
                "GC_Content": round(candidate["GC_Content"], 2),
                "Seed_GC_Content": round(candidate["Seed_GC_Content"], 2),
                "Specificity_Score": round(candidate["Specificity_Score"], 2),
                "Occurrence_Count": candidate["Occurrence_Count"],
                "Risk_Level": candidate["Risk_Level"],
                "Rationale": candidate["Rationale"],
                "Composite_Score": round(candidate["Composite_Score"], 2),
            }
        )
    return buffer.getvalue()


def run_analysis(uploaded_file) -> dict:
    records = parse_fasta(uploaded_file)
    candidates = enrich_candidates(build_candidate_rows(records))
    analysis_run = summarize_run(candidates, uploaded_file.name, len(records))
    shortlist = build_shortlist(candidates, limit=12)

    return {
        "analysis_run": analysis_run,
        "charts": generate_charts(candidates, shortlist),
        "qualified_candidates": shortlist,
        "report_csv": build_csv(candidates),
        "summary": {
            "total": len(candidates),
            "qualified": len(shortlist),
            "record_count": len(records),
            "mean_efficiency": round(sum(item["Predicted_Efficiency"] for item in candidates) / len(candidates) * 100, 1),
            "top_efficiency": round(max(item["Predicted_Efficiency"] for item in candidates) * 100, 1),
            "mean_gc_content": round(sum(item["GC_Content"] for item in candidates) / len(candidates), 1),
            "low_risk_count": sum(1 for item in candidates if item["Risk_Level"] == "Low"),
        },
    }
