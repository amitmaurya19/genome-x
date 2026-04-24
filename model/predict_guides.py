import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

import config
import feature_engineering as fe


def reverse_complement(seq):
    complement = str.maketrans("ACGT", "TGCA")
    return seq.translate(complement)[::-1]


def parse_fasta(fasta_path):
    records = []
    current_id = None
    sequence_chunks = []

    with open(fasta_path, "r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current_id:
                    records.append({"id": current_id, "seq": "".join(sequence_chunks).upper()})
                current_id = line[1:].strip() or f"record-{len(records) + 1}"
                sequence_chunks = []
            else:
                sequence_chunks.append(line)

    if current_id:
        records.append({"id": current_id, "seq": "".join(sequence_chunks).upper()})

    if not records:
        raise ValueError(f"No FASTA records found in {fasta_path}")
    return records


def extract_candidates(records):
    candidates = []

    for record in records:
        sequence = record["seq"]
        record_length = len(sequence)
        strands = [
            ("+", sequence),
            ("-", reverse_complement(sequence)),
        ]

        for strand, working_sequence in strands:
            for index in range(len(working_sequence) - (config.SEQUENCE_LENGTH + config.PAM_LENGTH) + 1):
                guide = working_sequence[index:index + config.SEQUENCE_LENGTH]
                pam = working_sequence[index + config.SEQUENCE_LENGTH:index + config.SEQUENCE_LENGTH + config.PAM_LENGTH]
                if pam.endswith(config.PAM_SUFFIX):
                    if strand == "+":
                        start = index + 1
                        end = index + config.SEQUENCE_LENGTH
                    else:
                        start = record_length - (index + config.SEQUENCE_LENGTH + config.PAM_LENGTH) + 1
                        end = start + config.SEQUENCE_LENGTH - 1

                    candidates.append(
                        {
                            "record_id": record["id"],
                            "strand": strand,
                            "start": start,
                            "end": end,
                            "guide_sequence": guide,
                            "pam": pam,
                        }
                    )

    if not candidates:
        raise ValueError("No candidate guides were found with an NGG PAM on either strand.")
    return candidates


def specificity_proxy(seq):
    gc = fe.calculate_gc(seq)
    entropy = fe.shannon_entropy(seq)
    longest_run = fe.longest_homopolymer(seq)

    gc_component = max(0.0, 1 - abs(gc - 50) / 50) * 45
    entropy_component = (entropy / 2.0) * 25
    homopolymer_component = max(0.0, 20 - max(0, longest_run - 3) * 6)
    motif_component = 10 if "TTTT" not in seq else 0
    return round(min(100.0, gc_component + entropy_component + homopolymer_component + motif_component), 2)


def composite_score(predicted_efficiency, specificity_score, gc_content):
    gc_fit = max(0.0, 100 - abs(gc_content - 50) * 4)
    return round((predicted_efficiency * 100 * 0.60) + (specificity_score * 0.25) + (gc_fit * 0.15), 2)


def classify_risk(predicted_efficiency, specificity_score, gc_content):
    if predicted_efficiency >= 0.82 and specificity_score >= 78 and 40 <= gc_content <= 60:
        return "Low"
    if predicted_efficiency >= 0.68 and specificity_score >= 65 and 35 <= gc_content <= 65:
        return "Moderate"
    return "High"


def load_model_bundle(model_path):
    bundle = joblib.load(model_path)
    if not isinstance(bundle, dict) or "model" not in bundle:
        raise ValueError("Expected a model bundle with 'model' and 'feature_columns'. Retrain with the new train_model.py first.")
    return bundle


def parse_args():
    parser = argparse.ArgumentParser(description="Score CRISPR guide candidates from a FASTA file.")
    parser.add_argument("--input", type=str, default=str(config.INPUT_FASTA), help="Path to the FASTA file to scan.")
    parser.add_argument("--model", type=str, default=str(config.MODEL_FILE), help="Path to the trained Genome-X model bundle.")
    parser.add_argument("--full-output", type=str, default=str(config.OUTPUT_CSV), help="CSV path for the full ranked candidate list.")
    parser.add_argument("--filtered-output", type=str, default=str(config.FINAL_OUTPUT_FILE), help="CSV path for the filtered high-priority guide list.")
    parser.add_argument("--summary-output", type=str, default=str(config.PREDICTION_SUMMARY_FILE), help="JSON path for summary statistics.")
    parser.add_argument("--min-score", type=float, default=config.MIN_QUALIFIED_SCORE, help="Minimum model score for shortlist export.")
    parser.add_argument("--top-n", type=int, default=config.TOP_N_EXPORT, help="Maximum number of shortlisted guides to export.")
    return parser.parse_args()


def main():
    args = parse_args()
    model_bundle = load_model_bundle(Path(args.model))
    fasta_path = Path(args.input)

    print(f"[*] Loading FASTA from {fasta_path.name}")
    records = parse_fasta(fasta_path)
    print(f"[*] Scanning {len(records)} record(s) on both strands for SpCas9 guides...")
    candidates = pd.DataFrame(extract_candidates(records))

    features = fe.encode_sequence(candidates["guide_sequence"].tolist())
    features = features.reindex(columns=model_bundle["feature_columns"], fill_value=0)
    predictions = model_bundle["model"].predict(features)

    candidates["predicted_efficiency"] = predictions
    candidates["gc_content"] = candidates["guide_sequence"].apply(fe.calculate_gc)
    candidates["seed_gc_content"] = candidates["guide_sequence"].apply(lambda seq: fe.calculate_gc(seq[10:]))
    candidates["specificity_proxy"] = candidates["guide_sequence"].apply(specificity_proxy)
    candidates["occurrence_count"] = candidates.groupby("guide_sequence")["guide_sequence"].transform("size")
    candidates["multi_hit_penalty"] = candidates["occurrence_count"].apply(lambda count: min(18, max(0, count - 1) * 3))
    candidates["specificity_proxy"] = (candidates["specificity_proxy"] - candidates["multi_hit_penalty"]).clip(lower=0)
    candidates["composite_score"] = candidates.apply(
        lambda row: composite_score(row["predicted_efficiency"], row["specificity_proxy"], row["gc_content"]),
        axis=1,
    )
    candidates["risk_level"] = candidates.apply(
        lambda row: classify_risk(row["predicted_efficiency"], row["specificity_proxy"], row["gc_content"]),
        axis=1,
    )

    candidates = candidates.sort_values(
        by=["composite_score", "predicted_efficiency", "specificity_proxy"],
        ascending=False,
    ).reset_index(drop=True)
    candidates.to_csv(args.full_output, index=False)

    filtered = candidates[
        (candidates["predicted_efficiency"] >= args.min_score)
        & (candidates["risk_level"] != "High")
        & (candidates["gc_content"].between(35, 65))
    ]
    filtered = filtered.drop_duplicates(subset=["guide_sequence"]).head(args.top_n)
    filtered.to_csv(args.filtered_output, index=False)

    summary = {
        "records_scanned": len(records),
        "candidates_found": int(len(candidates)),
        "qualified_guides": int(len(filtered)),
        "top_predicted_efficiency": round(float(candidates.iloc[0]["predicted_efficiency"]), 4),
        "mean_predicted_efficiency": round(float(candidates["predicted_efficiency"].mean()), 4),
    }
    with open(args.summary_output, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print("\n------------------------------------------------")
    print("   Genome-X FASTA Prediction Summary")
    print(f"   Records scanned:            {summary['records_scanned']}")
    print(f"   Candidate guides found:     {summary['candidates_found']}")
    print(f"   Qualified guides exported:  {summary['qualified_guides']}")
    print(f"   Top predicted efficiency:   {summary['top_predicted_efficiency']:.4f}")
    print(f"   Mean predicted efficiency:  {summary['mean_predicted_efficiency']:.4f}")
    print("------------------------------------------------\n")
    print(f"[OK] Full predictions saved to: {args.full_output}")
    print(f"[OK] Filtered guides saved to: {args.filtered_output}")
    print(f"[OK] Prediction summary saved to: {args.summary_output}")


if __name__ == "__main__":
    main()
