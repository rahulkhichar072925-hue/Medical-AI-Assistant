import pandas as pd
import streamlit as st
from PIL import Image

import symptom_model as sm
import image_model as im
import lab_report_model as lm
import report_parser as rp
from io import BytesIO
from datetime import datetime


def make_pdf(title, lines=None, sections=None):
    """Create a polished educational report PDF using only the standard library."""
    import textwrap

    def escape_pdf(value):
        safe = str(value).encode("ascii", errors="replace").decode("ascii")
        return safe.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    if sections is None:
        sections = [("Report summary", lines or [])]
    page_commands = []
    commands = []
    page_number = 1
    cursor = 654

    def add_text(x, y, value, size=10, color=(0.15, 0.20, 0.23), bold=False):
        r, g, b = color
        face = "F2" if bold else "F1"
        commands.append(f"{r} {g} {b} rg BT /{face} {size} Tf {x} {y} Td ({escape_pdf(value)}) Tj ET")

    def add_header():
        commands.append("0.08 0.31 0.29 rg 0 690 612 102 re f")
        add_text(42, 762, "MEDICAL AI ASSISTANT  /  EDUCATIONAL REPORT", 9, (0.82, 0.94, 0.91), True)
        add_text(42, 731, title[:65], 19, (1, 1, 1), True)
        add_text(42, 709, f"Generated {datetime.now().strftime('%d %b %Y, %H:%M')}", 9, (0.86, 0.94, 0.93))

    def finish_page():
        nonlocal commands
        commands.append("0.83 0.88 0.87 RG 0.7 w 42 42 m 570 42 l S")
        add_text(42, 27, "For educational use only. Not a diagnosis or a substitute for professional care.", 8,
                 (0.35, 0.40, 0.41))
        add_text(535, 27, f"Page {page_number}", 8, (0.35, 0.40, 0.41))
        page_commands.append("\n".join(commands))

    add_header()
    for section_title, items in sections:
        items = list(items)
        needed = 43 + max(1, len(items)) * 16
        if cursor - needed < 58:
            finish_page()
            page_number += 1
            commands = []
            add_header()
            cursor = 654
        commands.append(f"0.89 0.95 0.93 rg 42 {cursor - 8} 528 24 re f")
        add_text(52, cursor, section_title.upper(), 9, (0.08, 0.31, 0.29), True)
        cursor -= 27
        if not items:
            items = ["No items to display."]
        for item in items:
            for part in (textwrap.wrap(str(item), 92) or [""]):
                if cursor < 60:
                    finish_page()
                    page_number += 1
                    commands = []
                    add_header()
                    cursor = 654
                add_text(54, cursor, part)
                cursor -= 16
        cursor -= 11
    finish_page()

    objects = [None, b"<< /Type /Catalog /Pages 2 0 R >>", b"", b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
               b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>"]
    page_ids = []
    for i, page_content in enumerate(page_commands):
        page_id, stream_id = 5 + i * 2, 6 + i * 2
        page_ids.append(page_id)
        stream = page_content.encode("ascii")
        objects.extend([
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> /Contents {stream_id} 0 R >>".encode("ascii"),
            f"<< /Length {len(stream)} >>\nstream\n".encode("ascii") + stream + b"\nendstream",
        ])
    objects[2] = f"<< /Type /Pages /Kids [{' '.join(f'{i} 0 R' for i in page_ids)}] /Count {len(page_ids)} >>".encode("ascii")
    output = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]
    for object_id, body in enumerate(objects[1:], start=1):
        offsets.append(len(output))
        output.extend(f"{object_id} 0 obj\n".encode("ascii") + body + b"\nendobj\n")
    xref_offset = len(output)
    output.extend(f"xref\n0 {len(objects)}\n0000000000 65535 f \n".encode("ascii"))
    for offset in offsets[1:]:
        output.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    output.extend(f"trailer\n<< /Size {len(objects)} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF".encode("ascii"))
    return bytes(output)


def symptom_relief_steps(selected_symptoms):
    """Return general, low-risk comfort guidance based on selected symptom words."""
    terms = {str(item).lower().replace(" ", "_") for item in selected_symptoms}
    tips = ["Rest when possible, drink fluids as comfortable, and note whether symptoms are improving or getting worse."]
    respiratory = {"cough", "dry_cough", "productive_cough", "runny_nose", "nasal_congestion", "congestion",
                   "continuous_sneezing", "sneezing", "sore_throat", "throat_irritation", "phlegm"}
    stomach = {"nausea", "vomiting", "diarrhea", "diarrhoea", "stomach_pain", "abdominal_pain", "belly_pain"}
    skin = {"itching", "skin_rash", "rash", "red_spots_over_body", "skin_redness"}
    dizzy = {"dizziness", "spinning_movements", "spinning_sensation", "loss_of_balance", "unsteadiness"}
    urinary = {"burning_micturition", "burning_urination", "painful_walking", "bladder_discomfort", "continuous_feel_of_urine"}
    headache = {"headache", "severe_headache", "pain_behind_the_eyes"}
    fever = {"high_fever", "mild_fever", "fever", "shivering", "chills"}

    if terms & respiratory:
        tips.append("For nose or throat discomfort, try saline nasal spray and warm salt-water gargles; avoid smoke and other irritants.")
    if terms & stomach:
        tips.append("If nauseated or losing fluids, take frequent small sips of water or oral rehydration solution. Eat when able; choose light food and avoid fatty or spicy meals for now.")
    if terms & skin:
        tips.append("For itchy skin, use a cool damp cloth, avoid scratching, and stop any newly introduced skin product that may be irritating it.")
    if terms & dizzy:
        tips.append("Sit or lie down until dizziness passes, stand up slowly, and avoid driving or climbing while dizzy.")
    if terms & urinary:
        tips.append("Urinary pain or burning needs medical assessment; arrange prompt advice from a clinician rather than relying on home care alone.")
    if terms & headache:
        tips.append("Rest in a quiet, dim room and drink fluids if you can. A sudden severe headache needs urgent medical assessment.")
    if terms & fever:
        tips.append("Rest and drink fluids as comfortable; monitor the temperature and seek medical advice if fever is severe, persistent, or worsening.")

    urgent_terms = {"chest_pain", "breathlessness", "shortness_of_breath", "difficulty_breathing", "unconsciousness",
                    "confusion", "weakness_of_one_body_side", "slurred_speech"}
    urgent = bool(terms & urgent_terms)
    if urgent:
        tips.append("Because a potentially urgent symptom was selected, seek urgent medical help now if it is severe, sudden, or worsening.")
    else:
        tips.append("Seek medical advice if symptoms worsen, persist, or concern you; use emergency services for severe or sudden symptoms.")
    return tips

st.set_page_config(page_title="AI Medical Diagnosis Assistant", page_icon="🩺", layout="wide")

PAGE_OPTIONS = {
    "Home": "home",
    "Symptoms": "symptoms",
    "Imaging": "imaging",
    "Lab reports": "reports",
    "Model information": "metrics",
}
PAGE_DESCRIPTIONS = {
    "Home": "A simple starting point for the project.",
    "Symptoms": "Explore symptom patterns for educational use.",
    "Imaging": "Review image-model outputs within their trained categories.",
    "Lab reports": "Extract lab values from reports or try the structured CSV demo.",
    "Model information": "Review model scope, evaluation data, and limitations.",
}

LANG = {
    "English": {"title": "Medical AI Assistant", "language": "Language", "plain": "Show a plain-language safety note", "urgent": "If you have severe trouble breathing, chest pain, fainting, new confusion, or sudden weakness, seek emergency care now."},
    "हिन्दी": {"title": "मेडिकल AI सहायक", "language": "भाषा", "plain": "सरल भाषा में जरूरी सूचना दिखाएँ", "urgent": "सांस लेने में गंभीर कठिनाई, सीने में दर्द, बेहोशी, अचानक भ्रम या कमजोरी हो तो तुरंत आपातकालीन सहायता लें।"},
}

def sync_section_to_url():
    st.query_params["section"] = PAGE_OPTIONS[st.session_state["section_nav"]]


requested_section = st.query_params.get("section", "home")
section_labels = {value: label for label, value in PAGE_OPTIONS.items()}
st.session_state["section_nav"] = section_labels.get(requested_section, "Home")
with st.sidebar:
    st.markdown("## Menu")
    st.caption("Choose a workspace")
    st.radio(
        "Workspace section",
        options=list(PAGE_OPTIONS),
        key="section_nav",
        label_visibility="collapsed",
        on_change=sync_section_to_url,
    )
    st.divider()
    st.markdown("## Preferences")
    language = st.selectbox("Language / भाषा", list(LANG), key="language")
    plain_language = st.checkbox(LANG[language]["plain"], value=True)
    larger_text = st.checkbox("Larger text", value=False)
    high_contrast = st.checkbox("Higher contrast", value=False)
    st.markdown("#### Accent color (RGB)")
    red, green, blue = st.columns(3)
    accent_r = red.slider("Red", 0, 255, 22, key="accent_red")
    accent_g = green.slider("Green", 0, 255, 119, key="accent_green")
    accent_b = blue.slider("Blue", 0, 255, 101, key="accent_blue")
    st.markdown(
        f"<div style='height:1.8rem;border-radius:0.5rem;background:rgb({accent_r},{accent_g},{accent_b});border:1px solid #9aaca8'></div>",
        unsafe_allow_html=True,
    )
T = LANG[language]
accent_color = f"rgb({accent_r}, {accent_g}, {accent_b})"
accent_soft = f"rgba({accent_r}, {accent_g}, {accent_b}, 0.14)"
accent_hover = f"rgb({int(accent_r * 0.78)}, {int(accent_g * 0.78)}, {int(accent_b * 0.78)})"
accent_luma = 0.2126 * accent_r + 0.7152 * accent_g + 0.0722 * accent_b
accent_text = "#173a35" if accent_luma > 155 else "#ffffff"
hover_luma = 0.2126 * accent_r * 0.78 + 0.7152 * accent_g * 0.78 + 0.0722 * accent_b * 0.78
hover_text = "#173a35" if hover_luma > 155 else "#ffffff"


@st.cache_resource
def load_image_model(model_path: str):
    return im.load(model_path)


@st.cache_resource
def load_lab_report_model():
    return lm.load()


@st.cache_data
def load_extra_dataset_summaries():
    root = sm.BASE_DIR / "data" / "external"
    summaries = {}
    heart_path = root / "uci_heart_disease" / "processed.cleveland.data"
    if heart_path.exists():
        heart = pd.read_csv(heart_path, header=None, na_values="?")
        summaries["Heart Disease (Cleveland)"] = (
            len(heart), heart.iloc[:, -1].fillna("Missing").astype(str).value_counts().sort_index()
        )
    breast_path = root / "uci_breast_cancer_wisconsin_diagnostic" / "wdbc.data"
    if breast_path.exists():
        breast = pd.read_csv(breast_path, header=None)
        summaries["Breast Cancer Wisconsin (Diagnostic)"] = (
            len(breast), breast.iloc[:, 1].astype(str).value_counts().sort_index()
        )
    diabetes_path = root / "uci_diabetes_130_us_hospitals" / "diabetic_data.csv"
    if diabetes_path.exists():
        labels = pd.read_csv(diabetes_path, usecols=["readmitted"])["readmitted"]
        summaries["Diabetes 130-US Hospitals (readmission)"] = (
            len(labels), labels.fillna("Missing").astype(str).value_counts().sort_index()
        )
    return summaries

st.markdown(
    """
    <style>
    [data-testid="stAppViewContainer"] {
        background: linear-gradient(180deg, #f3f8f7 0%, #f7f8fb 260px, #f7f8fb 100%);
    }
    [data-testid="stHeader"] { background: transparent; }
    .block-container { max-width: 1120px; padding-top: 1.1rem; padding-bottom: 2rem; }
    [data-testid="stVerticalBlock"] { gap: 0.7rem; }
    [data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: 0.45rem; }
    [data-testid="stMarkdownContainer"] p { margin-bottom: 0.35rem; }
    h1, h2, h3 { margin-top: 0.35rem !important; margin-bottom: 0.35rem !important; }
    h1, h2, h3 { color: #173a35; letter-spacing: -0.025em; }
    h1 { font-size: 2.15rem !important; }
    [data-testid="stSidebar"] { background: #f0f6f4; }
    [data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] {
        gap: 0.4rem; padding: 0.35rem; border: 1px solid #dfe9e6;
        border-radius: 0.9rem; background: rgba(255,255,255,0.82);
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label {
        border-radius: 0.65rem; padding: 0.45rem 1rem; transition: background 140ms ease;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label:has(input:checked) {
        background: #dcefe9; color: #145a4c; font-weight: 650;
    }
    .stButton > button, [data-testid="stDownloadButton"] > button {
        border-radius: 0.65rem; border: 0; background: #167765; color: white;
        font-weight: 600; transition: background 140ms ease, transform 140ms ease;
    }
    .stButton > button:hover, [data-testid="stDownloadButton"] > button:hover {
        background: #105e52; color: white; transform: translateY(-1px);
    }
    [data-testid="stFileUploaderDropzone"] {
        border: 1px dashed #9abdb4; border-radius: 0.85rem; background: #fbfdfc;
    }
    @media (max-width: 640px) {
        .block-container {
            max-width: 100%; padding: 0.65rem 0.8rem 1.5rem;
        }
        h1 { font-size: 1.7rem !important; line-height: 1.2 !important; }
        h2 { font-size: 1.35rem !important; }
        h3 { font-size: 1.15rem !important; }
        p, li, label, [data-testid="stCaptionContainer"] {
            overflow-wrap: anywhere; word-break: normal;
        }
        [data-testid="stHorizontalBlock"] {
            flex-wrap: wrap !important; gap: 0.75rem !important;
        }
        [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
            flex: 1 1 100% !important; width: 100% !important;
            min-width: 0 !important;
        }
        [data-testid="stImage"] img {
            display: block; max-width: 100% !important; height: auto !important;
        }
        [data-testid="stDataFrame"], [data-testid="stTable"] {
            max-width: 100%; overflow-x: auto;
        }
        .stButton > button, [data-testid="stDownloadButton"] > button {
            min-height: 2.75rem; width: 100%; white-space: normal;
        }
        [data-testid="stFileUploaderDropzone"] {
            padding: 0.75rem; min-height: 8rem;
        }
    }
    @media (max-width: 380px) {
        .block-container { padding-left: 0.55rem; padding-right: 0.55rem; }
        h1 { font-size: 1.5rem !important; }
        [data-testid="stMetricValue"] { font-size: 1.35rem !important; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)
st.markdown(
    f"""
    <style>
    [data-testid="stAppViewContainer"] {{
        background: linear-gradient(180deg, rgba({accent_r}, {accent_g}, {accent_b}, 0.18) 0%, rgba({accent_r}, {accent_g}, {accent_b}, 0.09) 100%) !important;
    }}
    h1, h2, h3 {{ color: {accent_color} !important; }}
    a {{ color: {accent_color} !important; }}
    [data-testid="stSelectbox"] [data-baseweb="select"] > div {{ border-color: {accent_color} !important; }}
    [data-testid="stProgress"] > div > div {{ background-color: {accent_color} !important; }}
    [data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {{
        background: {accent_soft} !important; color: {accent_color} !important;
    }}
    .stButton > button, [data-testid="stDownloadButton"] > button {{
        background: {accent_color} !important; color: {accent_text} !important;
    }}
    .stButton > button:hover, [data-testid="stDownloadButton"] > button:hover {{
        background: {accent_hover} !important; color: {hover_text} !important;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title(T["title"])
st.caption("A research and learning prototype for symptom patterns, images, and lab reports.")
st.warning(
    "Educational prototype only—not a medical device or a substitute for professional care. "
    "Results can be wrong; consult a qualified clinician."
)
if plain_language:
    st.info(T["urgent"])

active_section = st.session_state["section_nav"]
if larger_text or high_contrast:
    text_size = 19 if larger_text else 16
    contrast_rule = "body { color: #101820 !important; }" if high_contrast else ""
    st.markdown(
        f"<style>p, li, label, [data-testid='stCaptionContainer'] {{ font-size: {text_size}px !important; }} {contrast_rule}</style>",
        unsafe_allow_html=True,
    )
if active_section != "Home":
    st.markdown(f"### {active_section}")
    st.caption(PAGE_DESCRIPTIONS[active_section])

if active_section == "Home":
    st.markdown("## Welcome")
    st.write("Explore this educational prototype using symptom patterns, image classification, and lab report tools. Choose a section to get started.")
    st.caption("Results are for learning only and are not diagnoses or medical advice.")

    def open_section(section):
        st.query_params["section"] = PAGE_OPTIONS[section]

    cards = [
        ("Symptoms", "Compare selected symptoms with patterns in the reference dataset."),
        ("Imaging", "View an educational image-model result and attention overlay."),
        ("Lab reports", "Extract common lab values and review generic range flags."),
        ("Model information", "Explore datasets, charts, evaluation metrics, and limitations."),
    ]
    for start in range(0, len(cards), 2):
        columns = st.columns(2, gap="medium")
        for column, (section, description) in zip(columns, cards[start:start + 2]):
            with column:
                with st.container(border=True):
                    st.markdown(f"### {section}")
                    st.write(description)
                    st.button(f"Open {section}", key=f"home_{PAGE_OPTIONS[section]}",
                              use_container_width=True, on_click=open_section, args=(section,))

    st.divider()
    st.markdown("### Using the app")
    guide_cols = st.columns(3)
    for col, heading, detail in zip(
        guide_cols,
        ["1. Choose a tool", "2. Review the result", "3. Check the limitations"],
        ["Use the buttons here or the menu on the left.",
         "Predictions and extracted values can be uncertain.",
         "Use Model information to see dataset scope and known gaps."],
    ):
        with col:
            st.markdown(f"**{heading}**")
            st.caption(detail)

elif active_section == "Symptoms":
    try:
        bundle = sm.load()
    except (FileNotFoundError, ValueError) as e:
        st.error(f"Could not load or train the symptom model: {e}")
    except Exception as e:
        st.error(f"Unexpected symptom-model error: {e}")
    else:
        st.caption(f"Symptom reference data: {bundle['source']} | educational pattern matching only")
        symptom_labels = {" ".join(s.replace("_", " ").split()): s for s in bundle["symptoms"]}
        chosen_labels = st.multiselect(
            "Search and select all symptoms that apply",
            sorted(symptom_labels),
            key="symptom_choices",
            help="Type to search. Symptoms you do not select are treated as unknown, not absent.",
        )
        chosen = [symptom_labels[label] for label in chosen_labels]
        if len(chosen) == 1:
            st.info("One symptom is usually too nonspecific to narrow conditions. Select all symptoms that apply.")
        if st.button("Predict from symptoms"):
            if not chosen:
                st.info("Pick at least one symptom.")
            else:
                preds, _ = sm.predict(chosen)
                st.subheader("Closest symptom patterns in the reference data")
                st.caption("Scores show how often the selected symptoms appear in examples for each label; they are not probabilities or diagnoses.")
                for disease, score in preds:
                    st.write(f"**{disease}** - pattern match {score:.1%}")
                    rates_for_label = bundle["symptom_rates"].loc[disease, chosen]
                    matched = rates_for_label[rates_for_label > 0].sort_values(ascending=False).head(3).index
                    if len(matched):
                        st.caption("Selected symptoms most common in this label's examples: " + ", ".join(" ".join(s.replace("_", " ").split()) for s in matched) + ".")
                    else:
                        st.caption("None of the selected symptoms appeared in this label's reference examples.")
                    st.progress(min(score, 1.0))
                red_flags = {"chest pain", "shortness of breath", "breathlessness", "severe headache", "confusion",
                             "blood in stool", "difficulty breathing", "unconsciousness", "weakness of one body side"}
                selected = {c.lower() for c in chosen_labels}
                if selected & red_flags:
                    st.error("A selected symptom may need urgent medical assessment. Seek emergency care if it is severe or sudden.")
                relief_steps = symptom_relief_steps(chosen)
                st.subheader("General steps that may help you feel more comfortable")
                st.caption("These are general comfort measures, not treatment or a diagnosis. Follow any instructions from your own clinician.")
                for step in relief_steps:
                    st.markdown(f"- {step}")
                st.caption("Guidance sources: [MedlinePlus cold self-care](https://medlineplus.gov/ency/patientinstructions/000466.htm) · [NHS diarrhoea and vomiting](https://www.nhs.uk/symptoms/diarrhoea-and-vomiting/) · [MedlinePlus dizziness](https://medlineplus.gov/ency/article/003093.htm)")
                st.download_button("Download summary PDF", make_pdf("Symptom pattern summary", sections=[
                    ("Selected symptoms", [", ".join(chosen_labels)]),
                    ("Closest dataset patterns", [f"{disease} | Match score: {score:.1%}" for disease, score in preds]),
                    ("General comfort steps", relief_steps),
                    ("Interpretation and next steps", [
                        "Scores describe similarity to examples in the reference dataset. They are not probabilities or diagnoses.",
                        "Discuss persistent or concerning symptoms with a qualified clinician.",
                    ]),
                ]), "symptom_summary.pdf", "application/pdf")

elif active_section == "Imaging":
    st.write("Upload an X-ray for a limited educational image-classification demo.")
    image_models = {"Pneumonia demo (NORMAL / PNEUMONIA)": im.MODEL_PATH}
    fracture_model_path = im.BASE_DIR / "models" / "rib_fracture_model.pt"
    if fracture_model_path.exists():
        image_models["Rib-fracture research model"] = fracture_model_path
    selected_image_model = st.selectbox("Choose image model", list(image_models))
    try:
        image_model = load_image_model(str(image_models[selected_image_model]))
    except Exception as e:
        image_model = None
        st.error(f"Could not load the image model: {e}")
    if image_model is None:
        st.warning("No trained image model is available yet. Uploading an image will show a setup message.")
        image_classes = []
    else:
        image_classes = image_model[1]
        st.info(
            "This model can only compare images against its trained labels: "
            f"{', '.join(image_classes)}. It does not assess other findings."
        )
        if not any("fracture" in name.lower() for name in image_classes):
            st.error(
                "Rib fracture is not one of this model's labels. A result such as NORMAL or "
                "PNEUMONIA does not evaluate or rule out a fracture. Please have the X-ray "
                "reviewed by a qualified radiologist/clinician."
            )
        st.caption(
            "The percentages below are uncalibrated model scores among these labels, "
            "not diagnostic confidence or probabilities of disease."
        )
    img_file = st.file_uploader("Image", type=["png", "jpg", "jpeg"], key="img")
    if img_file:
        try:
            img = Image.open(img_file).convert("RGB")
            c1, c2 = st.columns(2)
            c1.image(img, caption="Uploaded image", use_container_width=True)
            ranked, overlay = im.predict(img, image_model)
            c2.image(overlay, caption="Grad-CAM: regions that influenced the prediction", use_container_width=True)
            st.subheader("Model scores (not a diagnosis)")
            for cls, p in ranked:
                st.write(f"**{cls}** - score {p:.1%}")
            st.caption("The Grad-CAM overlay highlights image regions that influenced the model. It does not show a confirmed abnormality or explain causation.")
            st.download_button("Download image summary PDF", make_pdf("Image model summary", sections=[
                ("Model used", [selected_image_model]),
                ("Model scores", [f"{cls} | Score: {p:.1%}" for cls, p in ranked]),
                ("Interpretation and next steps", [
                    "Scores are uncalibrated comparisons among the model's trained labels.",
                    "This output is not a diagnosis. Have medical images reviewed by a qualified clinician.",
                ]),
            ]), "image_summary.pdf", "application/pdf")
        except FileNotFoundError as e:
            st.error(str(e))
        except Exception as e:
            st.error(f"Image analysis failed: {e}")

elif active_section == "Lab reports":
    st.write("Upload a blood/lab report (PDF, photo, or text).")
    lab_model = load_lab_report_model()
    if lab_model:
        metrics = lab_model["metrics"]
        st.caption(
            "Optional structured-CSV research model trained on the included Kaggle diabetes "
            f"dataset (held-out ROC-AUC {metrics['roc_auc']:.3f}; accuracy {metrics['accuracy']:.1%})."
        )
        st.warning(
            "This model only accepts a one-row CSV with the exact training columns and matching "
            "value scales. It does not interpret PDFs, photos, or free-text reports and is not "
            "a diagnosis."
        )
    else:
        st.info("The optional structured-lab demo model is not trained yet.")
    rep = st.file_uploader("Report", type=["pdf", "png", "jpg", "jpeg", "txt", "csv"], key="rep")
    manual_text = st.text_area(
        "Or paste lab values",
        placeholder="Example:\nHemoglobin 10.2 g/dL\nWBC 13.1 x10^3/uL\nCreatinine 1.8 mg/dL",
        key="manual_lab_text",
    )
    text = manual_text
    if rep:
        file_bytes = rep.getvalue()
        dataset_csv = rep.name.lower().endswith(".csv") and lm.is_dataset_csv(file_bytes)
        if dataset_csv:
            text = ""
            if lab_model is None:
                st.warning("Train the optional CSV demo first with: python lab_report_model.py")
            else:
                try:
                    label, score = lm.predict_csv(file_bytes, lab_model)
                    st.subheader("Research dataset score (not a diagnosis)")
                    st.write(f"Predicted source-dataset label: **{label}**")
                    st.write(f"Uncalibrated model score for label 1: **{score:.1%}**")
                except ValueError as e:
                    st.error(str(e))
        else:
            try:
                text = rp.extract_text(file_bytes, rep.name)
            except Exception as e:
                st.error(f"Could not read file (is Tesseract installed?): {e}")
                text = ""
            text = st.text_area("Review and correct extracted report text", value=text, key="editable_extracted_text", height=180,
                                help="OCR may misread values. Check this text against the original report before interpreting it.")
        rows = rp.parse_values(text) if not dataset_csv else []
        if rows:
            df = pd.DataFrame(rows)
            st.dataframe(df.style.apply(
                lambda r: ["background-color:#ffd6d6" if r["Status"] != "Normal" else "" for _ in r], axis=1),
                use_container_width=True)
            st.download_button(
                "Download parsed results",
                df.to_csv(index=False).encode("utf-8"),
                file_name="lab_results.csv",
                mime="text/csv",
            )
            st.download_button("Download report summary PDF", make_pdf("Laboratory report summary", sections=[
                ("Extracted results", [
                    f"{r.Test} | Result: {r.Value} {r.Unit} | Flag: {r.Status} | Reference: {r.Reference}"
                    for _, r in df.iterrows()
                ]),
                ("Important information", [
                    "Automated extraction can contain errors. Check values and units against the original report.",
                    "Reference intervals are generic and may differ from the laboratory's ranges.",
                    "Abnormal flags are not diagnoses. Review results with a qualified clinician.",
                ]),
            ]), "lab_report_summary.pdf", "application/pdf")
            abn = df[df.Status != "Normal"]
            if len(abn):
                st.subheader("Findings")
                for _, r in abn.iterrows():
                    st.write(f"- **{r.Test}** is **{r.Status}** ({r.Value} {r.Unit}; ref {r.Reference}). {r['Possible meaning']}")
            else:
                st.success("All recognised values are within reference ranges.")
        elif text:
            st.info("No known lab values recognised in this report.")

elif active_section == "Model information":
    st.subheader("Evaluation and scope")
    st.write("Metrics describe performance on held-out examples from a particular dataset. They do not establish clinical accuracy or predict performance for an individual.")
    st.markdown("**Symptom patterns**")
    symptom_bundle = sm.load()
    symptom_data, _ = sm.load_data()
    symptom_counts = symptom_data.iloc[:, -1].astype(str).value_counts()
    st.write(f"Reference: {symptom_bundle['source']}. The table has {len(symptom_data):,} rows, {len(symptom_bundle['symptom_rates'])} diagnosis labels, and {len(symptom_bundle['symptoms'])} symptom fields.")
    st.caption("Each row is an example; symptom columns are recorded as present/absent and the last label names the dataset category. The model averages each selected symptom's frequency within each label. Its match score is not a probability.")
    st.markdown("Diagnosis examples by label (top 15)")
    st.bar_chart(symptom_counts.head(15), x_label="Dataset label", y_label="Rows")
    symptom_dir = sm.BASE_DIR / "data" / "external" / "symptoms"
    train_path, test_path = symptom_dir / "Training.csv", symptom_dir / "Testing.csv"
    if train_path.exists() and test_path.exists():
        train_symptoms, test_symptoms = pd.read_csv(train_path), pd.read_csv(test_path)
        target_col = "prognosis" if "prognosis" in train_symptoms.columns else "disease"
        split_counts = pd.concat([
            train_symptoms[target_col].astype(str).value_counts().rename("Training"),
            test_symptoms[target_col].astype(str).value_counts().rename("Testing"),
        ], axis=1).fillna(0)
        split_counts["Total"] = split_counts["Training"] + split_counts["Testing"]
        st.write(f"The original files contain {len(train_symptoms):,} training rows and {len(test_symptoms):,} testing rows, with {len(train_symptoms.columns) - 1} symptom columns and a prognosis label.")
        st.markdown("Original training vs testing examples by diagnosis (top 15)")
        st.bar_chart(split_counts.sort_values("Total", ascending=False).head(15)[["Training", "Testing"]],
                     x_label="Diagnosis label", y_label="Rows")
        st.link_button("Download/source: Kaggle symptom dataset", "https://www.kaggle.com/datasets/kaushil268/disease-prediction-using-machine-learning")
        st.caption("Local copies: data/external/symptoms/Training.csv and Testing.csv. The app's data/symptoms.csv is the training file used by the current symptom pattern model.")
    with st.expander("How to read this dataset"):
        st.write("A bar is the number of examples carrying that label. Unequal bar heights mean the labels have different representation; the graph describes dataset composition, not how common conditions are in the real world.")
        st.write("This data does not provide a clean independent evaluation split for the current frequency-matching method. Accuracy, precision, recall, F1, and ROC-AUC are therefore not reported for symptom matching.")
    thyroid_path = sm.BASE_DIR / "data" / "lab" / "thyroid.csv"
    if thyroid_path.exists():
        thyroid_data = pd.read_csv(thyroid_path)
        thyroid_counts = thyroid_data["target"].fillna("Missing").value_counts().head(10)
        st.markdown("**Included thyroid dataset (not used by the current lab model)**")
        st.write(f"{len(thyroid_data):,} rows and {thyroid_data.shape[1] - 1} clinical/record fields, including thyroid hormone measurements and flags for missing measurements. The target column is the source dataset's thyroid category.")
        st.bar_chart(thyroid_counts, x_label="Thyroid target category (top 10)", y_label="Rows")
        st.caption("This thyroid dataset is included for exploration only; the current structured lab classifier is trained on the separate diabetes CSV.")
    model_info = load_lab_report_model()
    st.markdown("**Structured lab CSV demo**")
    if model_info:
        try:
            metrics = lm.evaluate_bundle(model_info)
        except Exception as e:
            metrics = model_info.get("metrics", {})
            st.warning(f"Could not recalculate held-out metrics from the included CSV: {e}")
        lab_data = pd.read_csv(lm.DATA_PATH)
        label_counts = pd.to_numeric(lab_data[lm.TARGET], errors="coerce").value_counts().sort_index()
        st.write(f"Source: {model_info.get('source', 'included diabetes dataset')}. {len(lab_data):,} records, nine model inputs (Age, Gender, BMI, Chol, TG, HDL, LDL, Cr, BUN), and binary Diagnosis target.")
        st.caption("The model uses a Random Forest with median imputation. A stratified 80/20 train/test split (fixed random seed) is used; metrics below are calculated on the held-out 20% at a 0.5 score threshold.")
        st.bar_chart(label_counts.rename(index={0: "Diagnosis 0", 1: "Diagnosis 1"}), x_label="Dataset target", y_label="Rows")
        m1, m2, m3 = st.columns(3)
        m1.metric("Accuracy", f"{metrics.get('accuracy', float('nan')):.1%}")
        m2.metric("Precision (class 1)", f"{metrics.get('precision', float('nan')):.1%}")
        m3.metric("Recall (class 1)", f"{metrics.get('recall', float('nan')):.1%}")
        m4, m5, m6 = st.columns(3)
        m4.metric("F1 (class 1)", f"{metrics.get('f1', float('nan')):.1%}")
        m5.metric("Specificity (class 0)", f"{metrics.get('specificity', float('nan')):.1%}")
        m6.metric("ROC-AUC", f"{metrics.get('roc_auc', float('nan')):.3f}")
        st.caption(f"Held-out rows: {metrics.get('test_rows', 'unknown')}. These scores only describe this dataset split and must not be interpreted as clinical performance.")
        cm = metrics.get("confusion_matrix")
        if cm:
            st.markdown("Confusion matrix at threshold 0.5")
            st.dataframe(pd.DataFrame([[cm['true_negative'], cm['false_positive']],
                                       [cm['false_negative'], cm['true_positive']]],
                                      index=["Actual 0", "Actual 1"],
                                      columns=["Predicted 0", "Predicted 1"]), use_container_width=True)
    else:
        st.info("The optional structured lab model is not available. Train it with python lab_report_model.py to record held-out metrics.")
    st.markdown("**Metric guide**")
    st.write("Accuracy: fraction of all predictions that are correct. Precision: among predicted class 1 cases, fraction truly class 1. Recall (sensitivity): among actual class 1 cases, fraction found by the model. F1: harmonic mean of precision and recall. Specificity: among actual class 0 cases, fraction correctly called 0. ROC-AUC: how well scores rank positive cases above negative cases across thresholds; 0.5 is random ranking and 1.0 is perfect ranking on the evaluated sample.")
    st.caption("Precision/recall depend on which category is class 1. Here that means Diagnosis=1. A false positive is predicted 1 but actually 0; a false negative is predicted 0 but actually 1.")
    st.markdown("**Image model**")
    st.write("The included X-ray dataset has 5,216 training images (1,341 NORMAL and 3,875 PNEUMONIA) and 624 test images (234 NORMAL and 390 PNEUMONIA). The model checkpoint does not record metrics on this test split, so precision, recall, F1, accuracy, and ROC-AUC are not presented as if they were measured.")
    st.bar_chart(pd.DataFrame({"Train": [1341, 3875], "Test": [234, 390]}, index=["NORMAL", "PNEUMONIA"]), x_label="Image label", y_label="Images")
    st.caption("Image data source: Kaggle Chest X-Ray Images (Pneumonia), attributed in data/DATA_SOURCES.md. Dataset class balance is not population prevalence.")
    st.markdown("### More public datasets for future experiments")
    st.caption("These datasets are included locally under data/external/uci_*. They are available for exploration but are not used by current predictions. Review source documentation and licenses before training a new model.")
    for dataset_name, (row_count, counts) in load_extra_dataset_summaries().items():
        st.markdown(f"**{dataset_name}: {row_count:,} rows**")
        st.bar_chart(counts, x_label="Target/category", y_label="Rows")
    st.link_button("UCI Heart Disease dataset", "https://archive.ics.uci.edu/dataset/45/heart+disease")
    st.write("Local files: `data/external/uci_heart_disease/`. Includes Cleveland, Hungarian, Switzerland, and Long Beach source files; the graph summarizes processed Cleveland labels. UCI lists CC BY 4.0; provide attribution when reusing.")
    st.link_button("UCI Breast Cancer Wisconsin (Diagnostic)", "https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic")
    st.write("Local files: `data/external/uci_breast_cancer_wisconsin_diagnostic/`. The graph summarizes benign/malignant labels. These are tabular measurements derived from digitized fine-needle aspirate images, not image files. UCI lists CC BY 4.0.")
    st.link_button("UCI Diabetes 130-US Hospitals", "https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008")
    st.write("Local files: `data/external/uci_diabetes_130_us_hospitals/`. The graph summarizes `readmitted` categories. This 1999-2008 hospital encounter dataset is distinct from the diabetes lab CSV used by the current model.")
    st.caption("All models are educational demos, are not clinically validated, and should not be used to decide treatment or delay care.")
