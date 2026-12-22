"""Lab-report reader: PDF / image / text -> text (OCR) -> lab values -> flags vs reference ranges."""
import io
import re

# name: (aliases, unit, low, high, hint_if_low, hint_if_high)   -- adult reference ranges, approximate
LAB_TESTS = {
    "Hemoglobin": (["hemoglobin", "haemoglobin", "hb"], "g/dL", 12.0, 17.5, "Possible anemia", "Possible polycythemia / dehydration"),
    "WBC": (["wbc", "total leucocyte count", "tlc", "white blood cell"], "x10^3/uL", 4.0, 11.0, "Leukopenia (e.g., viral infection, marrow issue)", "Leukocytosis (e.g., bacterial infection, inflammation)"),
    "Platelets": (["platelet count", "platelets", "plt"], "x10^3/uL", 150, 450, "Thrombocytopenia (e.g., dengue, other causes)", "Thrombocytosis"),
    "Fasting Glucose": (["fasting glucose", "fasting blood sugar", "fbs", "glucose fasting"], "mg/dL", 70, 99, "Hypoglycemia", "Impaired fasting glucose (100-125) / diabetes range (>=126)"),
    "HbA1c": (["hba1c", "glycated hemoglobin", "glycosylated hemoglobin"], "%", 4.0, 5.6, "-", "Prediabetes (5.7-6.4) / diabetes (>=6.5)"),
    "Total Cholesterol": (["total cholesterol", "cholesterol total"], "mg/dL", 0, 200, "-", "High cholesterol - cardiovascular risk"),
    "LDL": (["ldl cholesterol", "ldl"], "mg/dL", 0, 100, "-", "High LDL - cardiovascular risk"),
    "HDL": (["hdl cholesterol", "hdl"], "mg/dL", 40, 100, "Low HDL - cardiovascular risk", "-"),
    "Triglycerides": (["triglycerides", "tg"], "mg/dL", 0, 150, "-", "High triglycerides"),
    "Creatinine": (["serum creatinine", "creatinine"], "mg/dL", 0.6, 1.3, "-", "Possible reduced kidney function"),
    "Urea": (["blood urea", "urea"], "mg/dL", 15, 45, "-", "Possible kidney dysfunction / dehydration"),
    "TSH": (["tsh", "thyroid stimulating hormone"], "uIU/mL", 0.4, 4.5, "Possible hyperthyroidism", "Possible hypothyroidism"),
    "ALT (SGPT)": (["alt", "sgpt"], "U/L", 7, 56, "-", "Possible liver injury"),
    "AST (SGOT)": (["ast", "sgot"], "U/L", 10, 40, "-", "Possible liver / muscle injury"),
    "Vitamin D": (["vitamin d", "25-oh vitamin d"], "ng/mL", 30, 100, "Vitamin D deficiency", "-"),
    "Vitamin B12": (["vitamin b12", "b12"], "pg/mL", 200, 900, "B12 deficiency", "-"),
    "Sodium": (["sodium", "na+"], "mEq/L", 135, 145, "Possible hyponatremia", "Possible hypernatremia"),
    "Potassium": (["potassium", "k+"], "mEq/L", 3.5, 5.1, "Possible hypokalemia", "Possible hyperkalemia"),
    "Calcium": (["calcium", "serum calcium"], "mg/dL", 8.6, 10.2, "Possible hypocalcemia", "Possible hypercalcemia"),
    "Albumin": (["albumin", "serum albumin"], "g/dL", 3.5, 5.0, "Possible liver or nutrition disorder", "-"),
    "Bilirubin": (["total bilirubin", "bilirubin"], "mg/dL", 0.1, 1.2, "-", "Possible liver disease or hemolysis"),
    "ESR": (["esr", "erythrocyte sedimentation rate"], "mm/hr", 0, 20, "-", "Possible inflammation"),
    "CRP": (["c-reactive protein", "crp"], "mg/L", 0, 5, "-", "Possible inflammation"),
    "INR": (["inr"], "ratio", 0.8, 1.2, "Possible reduced anticoagulant effect", "Possible increased bleeding risk"),
    "RBC": (["rbc", "red blood cell"], "x10^6/uL", 4.2, 5.9, "Possible anemia", "Possible polycythemia"),
}


def extract_text(file_bytes: bytes, filename: str) -> str:
    name = filename.lower()
    if name.endswith(".csv"):
        import pandas as pd
        from io import BytesIO
        frame = pd.read_csv(BytesIO(file_bytes))
        return "\n".join(
            f"{column}: {value}"
            for column, value in frame.iloc[0].items()
            if pd.notna(value)
        )
    if name.endswith(".pdf"):
        import pdfplumber
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            text = "\n".join((p.extract_text() or "") for p in pdf.pages)
        if text.strip():
            return text
        # scanned PDF -> OCR each page
        import pytesseract
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            return "\n".join(pytesseract.image_to_string(p.to_image(resolution=200).original) for p in pdf.pages)
    if name.endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")):
        import pytesseract
        from PIL import Image
        return pytesseract.image_to_string(Image.open(io.BytesIO(file_bytes)))
    return file_bytes.decode("utf-8", errors="ignore")


def parse_values(text: str):
    results = []
    normalized = text.replace(",", "")
    for test, (aliases, unit, lo, hi, hint_lo, hint_hi) in LAB_TESTS.items():
        for alias in sorted(aliases, key=len, reverse=True):
            m = re.search(
                rf"(?im)^[^\r\n]*\b{re.escape(alias)}\b[^\r\n]*?(?<!\d)(\d+(?:\.\d+)?)",
                normalized,
            )
            if m:
                v = float(m.group(1))
                status, hint = "Normal", ""
                if v < lo:
                    status, hint = "LOW", hint_lo
                elif v > hi:
                    status, hint = "HIGH", hint_hi
                results.append({"Test": test, "Value": v, "Unit": unit, "Reference": f"{lo} - {hi}",
                                "Status": status, "Possible meaning": hint if hint != "-" else ""})
                break
    return results
