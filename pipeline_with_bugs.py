"""
Prenatal Imaging Data Pipeline
Origin Medical Research Lab -- Clinical Data Engineering

Ingests patient/study metadata and fetal biometry measurements, cleans and
normalizes key fields, merges the two sources into one analysis-ready
table, and produces a summary report + a visualization comparing clinics.

Run:
    python pipeline_with_bugs.py

Inputs (same folder):
    patient_studies.csv
    fetal_biometry.csv

Output:
    analysis_ready.csv
    clinic_summary.png
"""

import json
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

STUDIES_PATH = "patient_studies.csv"
BIOMETRY_PATH = "fetal_biometry.csv"


def load_data(studies_path, biometry_path):
    studies = pd.read_csv(studies_path)
    biometry = pd.read_csv(biometry_path)
    return studies, biometry


def parse_notes(notes_raw):
    """
    Some `notes` values contain a JSON blob with delivery context
    (twin pregnancy, fetal presentation). Extract it into a dict;
    plain free-text notes or missing notes just return {}.
    """
    
    if pd.isna(notes_raw):
        return {}
    text = str(notes_raw).strip()
    if text.startswith("{"):
        try:
            return json.loads(text)
        
        except Exception as e:
            print("json load failed - attempting cleaning")


            cleaned_text = text.replace(",}","}")

            if cleaned_text.count("{") > cleaned_text.count("}"):
                cleaned_text += "}"

            try:
                cleaned_text = json.loads(cleaned_text)
                return cleaned_text
                
            
            except json.JSONDecodeError as e:
                return {}

    return {}


def normalize_gestational_age(ga_raw):
    """
    Convert the many gestational-age formats we receive from clinics into
    decimal weeks:
        "24w3d"    -> 24.43
        "24.4"     -> 24.4
        "26 weeks" -> 26.0
    """
    if pd.isna(ga_raw):
        return np.nan

    ga_str = str(ga_raw).strip().lower()

    match = re.match(r"(\d+)w(\d+)d", ga_str)
    if match:
        weeks, days = int(match.group(1)), int(match.group(2))
        #modified from floor division rounding off to two decimal digits
        return weeks + round(days/7,2)  # convert extra days into a fraction of a week

    match = re.match(r"(\d+)\s*weeks?", ga_str)
    if match:
        return float(match.group(1))

    try:
        value = float(ga_str)
    except ValueError as e:
        print("error while datatype conversion")
        return np.nan

    # Negative values are invalid
    if value < 0:
        return np.nan

    # Values greater than 40 are assumed to be days
    if value > 40:
        return float(round(value / 7, 2))        

    try:
        return float(ga_str)
    except ValueError as e:
        return np.nan

def normalize_birth_weight(value):

    if pd.isna(value):
        return np.nan

    try:
        value = float(value)
    except Exception as e:
        return np.nan

    # Invalid negative values
    if value <= 0:
        return np.nan
        

    # Values below 100 assumed to be kilograms
    if value < 100:
        return round(value * 1000)

    # Values 100 or above assumed to be grams
    return round(value)


def normalize_outcome(value):

    if pd.isna(value):
        return np.nan

    value = str(value).strip().lower()

    # Normalize live birth variations
    if "live" in value:
        return "Live Birth"
    # Normalize stillbirth variations
    elif "still" in value:
        return "Stillbirth"
    else:
        return np.nan


def normalize_risk_flag(value):

    if pd.isna(value):
        return np.nan

    value = str(value).strip().lower()

    # Positive flags
    if value in ["y", "yes", "1"]:
        return "Yes"

    # Negative flags
    elif value in ["n", "no", "0"]:
        return "No"

    # Risk categories
    elif value == "normal":
        return "Normal"

    elif value == "low":
        return "Low"

    elif value == "high":
        return "High"

    else: 
        return np.NaN
        



def normalize_device_manufacturer(name_raw):
    """Collapse manufacturer name variants down to a canonical label."""
    if pd.isna(name_raw):
        return "Unknown"
    name = str(name_raw).strip().lower()
    if "ge" in name or "g.e" in name:
        return "GE Healthcare"
    elif "philips" in name:
        return "Philips"
    elif "samsung" in name:
        return "Samsung"
    elif "canon" in name:
        return "Canon Medical"
    else:
        return np.nan


def clean_studies(studies):
    studies = studies.copy()
    studies["gestational_age_weeks"] = studies["gestational_age_at_scan"].apply(
        normalize_gestational_age
    )
    studies["delivery_context"] = studies["notes"].apply(parse_notes)
    studies["birth_weight_gms"] = studies["birth_weight_g"].apply(normalize_birth_weight)
    studies["outcome_normalized"] = studies["outcome"].apply(normalize_outcome)
    studies["risk_flag__normalized"] = studies["risk_flag"].apply(normalize_risk_flag)
    studies["scan_date_parsed"] = pd.to_datetime(studies["scan_date"],format="mixed",errors="coerce",utc=True).dt.date
    return studies


def clean_biometry(biometry):
    biometry = biometry.copy()
    biometry["device_manufacturer_clean"] = biometry["device_manufacturer"].apply(
        normalize_device_manufacturer
    )
    return biometry


def merge_datasets(studies, biometry):
    """Join clinical metadata with the corresponding imaging measurements."""
    merged = studies.merge(biometry, on="study_id", how="inner")
    return merged


def flag_high_risk(merged, clinic_thresholds):
    """
    Flag a study as high risk if its gestational age falls below the
    clinic-specific threshold for early anomaly review.

    NOTE: this currently runs nightly against ~450 studies. Ops wants to
    point it at the full historical archive (~500K studies) next quarter.
    """
    # flags = []
    # for i in range(len(merged)):
    #     row = merged.iloc[i]
    #     threshold = None
    #     for clinic_row in clinic_thresholds.itertuples():
    #         if clinic_row.clinic_id == row["clinic_id"]:
    #             threshold = clinic_row.min_ga_weeks
    #             break
    #     is_flagged = (
    #         pd.notna(row["gestational_age_weeks"])
    #         and threshold is not None
    #         and row["gestational_age_weeks"] < threshold
    #     )
    #     flags.append(is_flagged)
    # merged = merged.copy()
    # merged["early_review_flag"] = flags
    # return merged
    merged = merged.copy()

    # Create a lookup series
    threshold_lookup_map = clinic_thresholds.set_index("clinic_id")["min_ga_weeks"]

    # Look up the threshold for each ID and compare it with original_val
    merged["early_review_flag"] = (
        merged["gestational_age_weeks"] < merged["clinic_id"].map(threshold_lookup_map)
    ).fillna(False)

    return merged


def summarize_by_clinic(merged):
    summary = (
        merged.groupby("clinic_id")
        .agg(
            n_studies=("study_id", "count"),
            avg_gestational_age=("gestational_age_weeks", "mean"),
            avg_bpd_mm=("bpd_mm", "mean"),
            pct_flagged=("early_review_flag", "mean"),
        )
        .reset_index()
    )
    return summary


def plot_clinic_summary(summary, out_path="clinic_summary.png"):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(summary["clinic_id"], summary["avg_gestational_age"])
    ax.set_ylabel("Avg. gestational age at scan (weeks)")
    ax.set_title("Average Gestational Age at Scan by Clinic")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main():
    studies, biometry = load_data(STUDIES_PATH, BIOMETRY_PATH)
    print(f"Loaded {len(studies)} study records and {len(biometry)} biometry records.")

    studies = clean_studies(studies)
    biometry = clean_biometry(biometry)

    merged = merge_datasets(studies, biometry)
    print(f"Merged dataset has {len(merged)} rows.")

    clinic_thresholds = pd.DataFrame(
        {
            "clinic_id": ["CLN-01", "CLN-02", "CLN-03", "CLN-04", "CLN-05", "CLN-06", "CLN-07"],
            "min_ga_weeks": [18, 20, 18, 22, 20, 18, 20],
        }
    )
    merged = flag_high_risk(merged, clinic_thresholds)

    summary = summarize_by_clinic(merged)
    print("\nClinic summary:")
    print(summary.to_string(index=False))

    merged.to_csv("analysis_ready.csv", index=False)
    plot_clinic_summary(summary)
    print("\nWrote analysis_ready.csv and clinic_summary.png")


if __name__ == "__main__":
    main()
