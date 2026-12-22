"""Symptom-pattern matching against a tabular reference dataset.

Uses data/symptoms.csv if present (columns: `disease`, then one 0/1 column per symptom,
e.g. the Kaggle "Disease Symptom Prediction" dataset). Otherwise it generates a small
SYNTHETIC dataset so the project runs end-to-end. Synthetic data is for demo only.
"""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "symptom_model.joblib"
CSV_PATH = BASE_DIR / "data" / "symptoms.csv"

# disease -> {symptom: probability the symptom appears} (illustrative synthetic data)
PROFILES = {
    "Common Cold": {"cough": .8, "runny_nose": .9, "sore_throat": .7, "sneezing": .8, "mild_fever": .3, "headache": .3, "fatigue": .4},
    "Influenza": {"high_fever": .9, "cough": .8, "body_ache": .9, "fatigue": .8, "headache": .7, "chills": .7, "sore_throat": .4, "loss_of_appetite": .5},
    "COVID-19": {"high_fever": .7, "dry_cough": .8, "fatigue": .8, "loss_of_smell": .7, "loss_of_taste": .6, "shortness_of_breath": .5, "body_ache": .6, "sore_throat": .4},
    "Pneumonia": {"high_fever": .8, "productive_cough": .9, "shortness_of_breath": .8, "chest_pain": .6, "chills": .7, "fatigue": .6, "rapid_breathing": .7},
    "Malaria": {"high_fever": .9, "chills": .9, "sweating": .8, "headache": .7, "nausea": .5, "vomiting": .4, "body_ache": .6},
    "Dengue": {"high_fever": .9, "severe_headache": .8, "pain_behind_eyes": .8, "joint_pain": .8, "skin_rash": .6, "nausea": .5, "fatigue": .7, "muscle_pain": .7},
    "Typhoid": {"high_fever": .9, "abdominal_pain": .7, "headache": .6, "constipation": .4, "diarrhea": .4, "fatigue": .7, "loss_of_appetite": .7, "coated_tongue": .5},
    "Gastroenteritis": {"diarrhea": .9, "vomiting": .8, "nausea": .8, "abdominal_pain": .8, "mild_fever": .4, "dehydration": .4, "abdominal_cramps": .8},
    "Diabetes (suspected)": {"frequent_urination": .9, "excessive_thirst": .9, "fatigue": .7, "blurred_vision": .5, "weight_loss": .5, "slow_healing": .4, "tingling_in_hands_or_feet": .5},
    "Hypertension (suspected)": {"headache": .6, "dizziness": .6, "blurred_vision": .3, "chest_pain": .2, "shortness_of_breath": .2, "nosebleed": .1},
    "Migraine": {"severe_headache": .95, "nausea": .6, "light_sensitivity": .8, "sound_sensitivity": .7, "vomiting": .3, "blurred_vision": .3, "aura": .4},
    "Asthma": {"wheezing": .9, "shortness_of_breath": .9, "dry_cough": .7, "chest_tightness": .8, "night_cough": .7},
    "Allergic Rhinitis": {"sneezing": .9, "runny_nose": .9, "nasal_congestion": .8, "itchy_eyes": .8, "watery_eyes": .7, "postnasal_drip": .6},
    "Anemia": {"fatigue": .9, "pale_skin": .7, "weakness": .8, "dizziness": .6, "shortness_of_breath": .5, "rapid_heartbeat": .5, "brittle_nails": .4},
    "Urinary Tract Infection": {"burning_urination": .9, "frequent_urination": .8, "lower_abdominal_pain": .7, "cloudy_urine": .6, "pelvic_pain": .5, "mild_fever": .3},
    "Acute Sinusitis": {"facial_pain": .8, "nasal_congestion": .9, "headache": .6, "thick_nasal_discharge": .8, "loss_of_smell": .5, "tooth_pain": .4},
    "Acid Reflux": {"heartburn": .9, "regurgitation": .8, "chest_pain": .4, "sore_throat": .5, "chronic_cough": .5, "difficulty_swallowing": .3},
    "Irritable Bowel Syndrome": {"abdominal_pain": .8, "abdominal_cramps": .8, "bloating": .9, "diarrhea": .6, "constipation": .6, "mucus_in_stool": .4},
    "Appendicitis": {"lower_right_abdominal_pain": .9, "nausea": .7, "vomiting": .6, "loss_of_appetite": .8, "mild_fever": .5, "abdominal_tenderness": .8},
    "Gallstones": {"right_upper_abdominal_pain": .9, "nausea": .7, "vomiting": .5, "bloating": .6, "pain_after_fatty_meal": .8, "jaundice": .4},
    "Hypothyroidism": {"fatigue": .8, "weight_gain": .7, "cold_intolerance": .8, "dry_skin": .7, "constipation": .6, "depression": .5, "hair_loss": .5},
    "Hyperthyroidism": {"weight_loss": .8, "rapid_heartbeat": .8, "heat_intolerance": .8, "tremor": .7, "anxiety": .7, "excessive_sweating": .7, "difficulty_sleeping": .6},
    "Dehydration": {"thirst": .9, "dry_mouth": .9, "decreased_urination": .8, "dizziness": .7, "weakness": .7, "headache": .5},
    "Acute Kidney Injury": {"decreased_urination": .9, "swelling": .7, "fatigue": .7, "nausea": .6, "confusion": .5, "shortness_of_breath": .5},
    "Skin Infection": {"skin_redness": .9, "skin_warmth": .8, "skin_swelling": .8, "skin_pain": .7, "pus": .6, "mild_fever": .4},
    "Conjunctivitis": {"eye_redness": .9, "eye_discharge": .8, "itchy_eyes": .7, "watery_eyes": .7, "eye_crusting": .6, "light_sensitivity": .4},
    "Vertigo": {"spinning_sensation": .9, "dizziness": .9, "nausea": .7, "vomiting": .5, "balance_problem": .8, "hearing_loss": .3},
    "Food Poisoning": {"vomiting": .9, "diarrhea": .9, "abdominal_cramps": .8, "nausea": .8, "mild_fever": .4, "weakness": .6},
    "Chickenpox": {"skin_rash": .9, "itching": .9, "mild_fever": .6, "fatigue": .6, "loss_of_appetite": .5, "blisters": .9},
}
SYMPTOMS = sorted({s for p in PROFILES.values() for s in p})
MODEL_VERSION = "positive-symptom-v2"


def synthetic_dataset(n_per_class=400, seed=42):
    rng = np.random.default_rng(seed)
    rows = []
    for disease, prof in PROFILES.items():
        for _ in range(n_per_class):
            row = {s: int(rng.random() < prof.get(s, 0.02)) for s in SYMPTOMS}  # small noise
            row["disease"] = disease
            rows.append(row)
    return pd.DataFrame(rows)


def load_data():
    if CSV_PATH.exists():
        df = pd.read_csv(CSV_PATH)
        if "disease" not in df.columns and "prognosis" in df.columns:
            df = df.rename(columns={"prognosis": "disease"})
        df = df.drop(columns=[col for col in df.columns if str(col).startswith("Unnamed:")], errors="ignore")
        if "disease" not in df.columns:
            raise ValueError("data/symptoms.csv must contain a 'disease' column")
        df["disease"] = df["disease"].astype(str).str.strip()
        return df, "real CSV"
    return synthetic_dataset(), "synthetic demo data"


def train():
    df, source = load_data()
    X, y = df.drop(columns="disease"), df["disease"]
    if X.shape[1] == 0:
        raise ValueError("data/symptoms.csv must contain at least one symptom column")
    if y.nunique() < 2:
        raise ValueError("The symptom dataset must contain at least two different diseases")
    symptom_rates = df.groupby("disease", sort=False)[X.columns].mean()
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "symptoms": list(X.columns),
        "symptom_rates": symptom_rates,
        "source": source,
        "model_version": MODEL_VERSION,
    }, MODEL_PATH)
    print(f"Built symptom patterns from {source}: {len(symptom_rates)} labels")
    return MODEL_PATH


def load():
    data, _ = load_data()
    current_symptoms = list(data.drop(columns="disease").columns)
    if not MODEL_PATH.exists():
        train()
    bundle = joblib.load(MODEL_PATH)
    if (
        bundle.get("model_version") != MODEL_VERSION
        or set(bundle.get("symptoms", [])) != set(current_symptoms)
        or "symptom_rates" not in bundle
    ):
        train()
        bundle = joblib.load(MODEL_PATH)
    return bundle


def predict(selected_symptoms, top_k=5):
    bundle = load()
    selected = set(selected_symptoms)
    unknown = selected.difference(bundle["symptoms"])
    if unknown:
        raise ValueError(f"Unknown symptoms: {', '.join(sorted(unknown))}")
    if not selected:
        raise ValueError("Select at least one symptom.")

    ordered_symptoms = [s for s in bundle["symptoms"] if s in selected]
    rates = bundle["symptom_rates"][ordered_symptoms].mean(axis=1)
    order = np.argsort(rates.to_numpy())[::-1][:top_k]
    return [(rates.index[i], float(rates.iloc[i])) for i in order], bundle


if __name__ == "__main__":
    train()
