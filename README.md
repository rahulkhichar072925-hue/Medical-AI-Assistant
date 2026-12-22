# AI Medical Diagnosis Assistant (educational)

Three modules in one Streamlit app:

| Module | Tech | Input |
|---|---|---|
| Symptom patterns | Dataset symptom-frequency matching | selected symptoms |
| Image classification demo | PyTorch ResNet18 transfer learning + Grad-CAM | Images matching the training dataset |
| Report analysis | pdfplumber + Tesseract OCR + rule engine | PDF / photo of lab report |

## Setup
```bash
# From the project folder
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
# Install Tesseract OCR: Windows installer / `sudo apt install tesseract-ocr` / `brew install tesseract`
python symptom_model.py          # trains the symptom model (synthetic data if no CSV)
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Open [share.streamlit.io](https://share.streamlit.io/) and connect the GitHub account that can access this repository.
2. Choose **Create app** and select repository `rahulkhichar072925-hue/Medical-AI-Assistant`, branch `main`, and entrypoint `app.py`.
3. Deploy. Community Cloud installs Python dependencies from `requirements.txt` and the OCR system package from `packages.txt`.

The deployed app includes model files and the tabular datasets committed to this repository. The multi-gigabyte raw chest X-ray archive and local `.venv` are excluded. The image model checkpoint is included. Scanned-PDF and image OCR needs Tesseract, installed from `packages.txt`.

## Interface
- Use the sidebar Menu to switch between Home, Symptoms, Imaging, Lab reports, and Model information. Sidebar preferences include language, the plain-language safety note, larger text, higher contrast, and an interactive RGB accent color.
- The Home page provides a short project overview and buttons to open each workspace section.
- The layout adapts to narrow screens: content columns stack, images and tables stay inside the viewport, and touch controls expand for easier tapping.
- The selected section is stored in the URL, so reloading the page keeps the same section open.
- A consistent light theme is configured in `.streamlit/config.toml` for readable text and controls.
- Symptom results show the selected features that contributed to each pattern match; image results include a Grad-CAM attention overlay and explanatory note.
- Report extraction can be reviewed and corrected before values are parsed. Parsed lab values and symptom/image summaries can be downloaded as PDFs.
- The Model information section shows held-out metrics for the optional structured lab model and explains dataset scope. The shipped image checkpoint has no recorded evaluation metrics.
- Dataset charts show symptom label counts, diabetes target counts, thyroid target counts, and chest X-ray train/test class counts. Model information reports accuracy, precision, recall, F1, specificity, ROC-AUC, and a confusion matrix for the structured diabetes model on its fixed stratified held-out split. The symptom matcher is not given classifier metrics because it is a frequency-ranking method without an independent evaluation split.
- The Model information page links to additional UCI Heart Disease, Breast Cancer Wisconsin (Diagnostic), and Diabetes 130-US Hospitals datasets and charts their label distributions. They are included as exploration data, not used by the app's current predictions.
- The symptom dataset's original `Training.csv` and `Testing.csv` are included under `data/external/symptoms/`. Model information charts their train/test label counts and links back to the Kaggle source; `data/symptoms.csv` is the training copy consumed by the existing pattern matcher.
- Those three UCI datasets are now downloaded and extracted under `data/external/uci_heart_disease/`, `data/external/uci_breast_cancer_wisconsin_diagnostic/`, and `data/external/uci_diabetes_130_us_hospitals/`. Their ZIP archives are retained alongside them. The Model information page charts their target distributions; no current prediction model consumes these datasets.
- The sidebar offers English/Hindi safety guidance and a toggle for the plain-language safety note.
- Symptom, image, and lab report sections include downloadable summaries. Files are generated in memory and are not saved by the app.
- The symptom section offers general, low-risk comfort measures based on selected symptoms, with care-seeking reminders. These are not diagnoses or treatment plans.

## Use real data (important for real accuracy)
- **Symptoms**: put a CSV at `data/symptoms.csv` with a `disease` column + 0/1 symptom columns
  (e.g. Kaggle "Disease Symptom Prediction"), then re-run `python symptom_model.py`.
- Included Kaggle data:
  - `data/symptoms.csv`: 42-disease symptom training data
  - `data/lab/thyroid.csv`: thyroid blood-test records
  - `data/lab/diabetes.csv`: diabetes blood-test records
- **Lab reports**: upload PDF, image, TXT, or CSV. CSV files use the first row as lab values.
- **Structured lab CSV demo**: train the optional dataset-scoped model with
  `.\.venv\Scripts\python.exe lab_report_model.py`. It uses the included CC0 diabetes table and
  only accepts a one-row CSV with the exact source columns (`Age`, `Gender`, `BMI`, `Chol`, `TG`,
  `HDL`, `LDL`, `Cr`, `BUN`) and matching value scales. It does not train a general report reader
  or diagnose disease.
- **X-ray**: the included model is trained only on Kaggle "Chest X-Ray Images (Pneumonia)" labels (NORMAL/PNEUMONIA). It cannot detect rib fractures. For a different finding, use an appropriately labeled and validated dataset. Download the dataset into `data/xray/train/{NORMAL,PNEUMONIA}`
  and `data/xray/val/...`, then `python image_model.py --data data/xray --epochs 5`.
- For other modalities (ECG chart images, skin lesions, CT), train another folder the same way.

### Optional rib-fracture research model (credentialed dataset)
The app does not ship with a fracture-trained model. VinDr-CXR includes radiologist-annotated
rib-fracture findings, but PhysioNet requires an account and acceptance of its dataset terms:
https://physionet.org/content/vindr-cxr/1.0.0/

After obtaining authorized access, extract the dataset so its root contains `Train/`, `Test/`,
and `Annotations/` (with `annotations_train.csv` and `annotations_test.csv`), then run:
```bash
.\.venv\Scripts\python.exe train_vindr.py --data-dir data\vindr-cxr --epochs 5 --batch-size 8
```
The script creates `models/rib_fracture_model.pt` and evaluates against the official test split.
Restart the app and choose **Rib-fracture research model** in the image tab. Training time depends
on hardware; CPU training may be slow. Do not mix in datasets with unclear licenses or incompatible
labels. This model is for research only and is not clinically validated.

## Symptom assistant
- The expanded demo profile includes common respiratory, gastrointestinal, metabolic, urinary,
  dermatologic, neurological, endocrine, and infectious conditions.
- Type in the symptom selector to search, then select all symptoms that apply. Unselected symptoms
  are treated as unknown, not absent.
- Results rank symptom-pattern matches in the reference data; scores are not probabilities,
  diagnoses, or evidence of clinical accuracy.
- The model is trained on synthetic demo data unless `data/symptoms.csv` is provided.

## Limitations
- Default symptom model uses synthetic data - for demo only.
- Image models are research demos, not clinically validated; results must not guide care.
- Image model scores only compare against the classes it was trained on; they cannot rule out other findings, including fractures.
- Lab ranges are generic adult ranges; real reports have their own ranges/units.
- The structured lab classifier is a dataset demonstration only; the CSV source does not document
  clinical unit scales sufficiently for general patient-report use.
- Never use for real medical decisions.
