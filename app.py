"""
ClauseWise — Minimal Streamlit demo app (ready-to-run)

Purpose:
- Upload PDF / DOCX / TXT
- Extract text, split into clauses (heuristic)
- For each clause: Simplify (using IBM Granite on Hugging Face Inference API) and extract entities (NER)

How to run:
1. Create a new file `clausewise_streamlit_app.py` and paste this entire file.
2. Install required packages:
   pip install streamlit pdfplumber python-docx requests spacy
   python -m spacy download en_core_web_sm

3. Recommended: get a Hugging Face API token (https://huggingface.co/settings/tokens) and paste it in the app sidebar.
   If you don't provide a token, the app will fall back to a local spaCy NER and a very short builtin simplifier.

4. Run:
   streamlit run clausewise_streamlit_app.py

Notes:
- This is a demo intended for non-coders. It uses the Hugging Face Inference API to call IBM Granite instruct model for simplification
  when you supply a HF token. Granite model names used (examples): `ibm/granite-3.1-8b-instruct`.
- Large Granite models may be behind rate/cost limits on HF; ensure you have access and watch usage.

"""

import streamlit as st
import pdfplumber
from docx import Document
import re
import json
import requests
import os
import tempfile
import spacy
from typing import List, Dict

# Load spaCy for fallback NER
try:
    nlp = spacy.load("en_core_web_sm")
except Exception:
    nlp = None

# ------------------------- Utility: Text extraction -------------------------

def extract_text_from_pdf(file_path: str) -> str:
    texts = []
    try:
        with pdfplumber.open(file_path) as pdf:
            for page in pdf.pages:
                t = page.extract_text()
                if t:
                    texts.append(t)
    except Exception as e:
        st.error(f"PDF parsing error: {e}")
    return "\n\n".join(texts)


def extract_text_from_docx(file_path: str) -> str:
    try:
        doc = Document(file_path)
        paras = [p.text for p in doc.paragraphs if p.text and p.text.strip()]
        return "\n\n".join(paras)
    except Exception as e:
        st.error(f"DOCX parsing error: {e}")
        return ""


def extract_text_from_txt(file_path: str) -> str:
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()
    except Exception as e:
        st.error(f"TXT parsing error: {e}")
        return ""


# ------------------------- Clause segmentation (heuristic) -------------------------

def split_into_clauses(text: str) -> List[Dict]:
    """Heuristic clause splitter.
    Splits on double newlines, numbered bullets, semicolons followed by newline, or headings.
    Returns list of dicts: {id:int, text:str}
    """
    if not text:
        return []

    # Normalize newlines
    t = re.sub(r"\r\n?", "\n", text)

    # First split by common clause separators
    chunks = re.split(r"\n\s*\n|(?<=\.|:)\n|\n\d+\.|\n\-\s", t)
    processed = []
    idc = 1
    for c in chunks:
        s = c.strip()
        # further split long paragraphs at sentence-like boundaries (but keep legal sentences together)
        if len(s) == 0:
            continue
        # If chunk is too long, try to split on numbered subclauses or semicolons
        if len(s) > 1200:
            sub = re.split(r";\s+(?=[A-Z])|(?<=;|\.|:)\s{2,}", s)
            for subc in sub:
                subc = subc.strip()
                if subc:
                    processed.append({"id": idc, "text": subc})
                    idc += 1
        else:
            processed.append({"id": idc, "text": s})
            idc += 1

    # Final tiny cleaning: merge very short lines with previous clause
    merged = []
    for item in processed:
        if merged and len(item["text"]) < 40:
            merged[-1]["text"] += " " + item["text"]
        else:
            merged.append(item)
    return merged


# ------------------------- Hugging Face Inference API helpers -------------------------

def hf_inference(model: str, token: str, inputs, params=None, timeout=60):
    """Call HF Inference API for given model and inputs.
    `inputs` can be a str or dict depending on model. Returns JSON result or raises.
    """
    API_URL = f"https://api-inference.huggingface.co/models/{model}"
    headers = {"Authorization": f"Bearer {token}"}
    payload = {"inputs": inputs}
    if params:
        payload["parameters"] = params
    response = requests.post(API_URL, headers=headers, json=payload, timeout=timeout)
    if response.status_code != 200:
        raise Exception(f"HF Inference API error {response.status_code}: {response.text}")
    return response.json()


# ------------------------- Simplification (uses IBM Granite via HF Inference if token present) -------------------------

def simplify_clause_granite(clause_text: str, hf_token: str) -> str:
    """Use IBM Granite instruct model on Hugging Face Inference API to simplify clause.
    Model name used: ibm/granite-3.1-8b-instruct (example). If you have a different granite model, update model_name.
    """
    model_name = "ibm/granite-3.1-8b-instruct"
    # few-shot prompt with short examples to guide simplification
    prompt = (
        "You are a helpful assistant that rewrites legal contract clauses into clear, plain English. "
        "Preserve obligations, timelines, and who must act. Keep it concise (1-3 sentences).")
    example = (
        "\n\nExample:\nOriginal: The Lessee shall, at its sole cost and expense, maintain the Premises in good and tenantable repair...\n"
        "Simplified: The tenant must keep the property in good condition and pay for repairs.\n\n"
    )
    final_prompt = prompt + example + "Original: \n" + clause_text + "\n\nSimplified:"
    try:
        res = hf_inference(model_name, hf_token, final_prompt, params={"max_new_tokens": 256, "temperature": 0.2})
        # res may be list or dict depending on model; handle common shapes
        if isinstance(res, list) and len(res) > 0 and "generated_text" in res[0]:
            return res[0]["generated_text"].strip()
        if isinstance(res, dict) and "generated_text" in res:
            return res["generated_text"].strip()
        # fallback: if API returns plain text
        return str(res)
    except Exception as e:
        return f"[Simplification failed: {e}]"


# ------------------------- Fallback simple simplifier -------------------------

def simple_simplify_local(clause_text: str) -> str:
    """Very small rule-based simplifier as fallback when no HF token is provided.
    It shortens long sentences and replaces common legal phrases with plain forms.
    """
    replacements = {
        "shall": "must",
        "hereinafter": "from now on",
        "whereas": "because",
        "notwithstanding": "despite",
        "pursuant to": "under",
        "in the event that": "if",
        "at its sole cost and expense": "and pay for it",
    }
    s = clause_text
    for k, v in replacements.items():
        s = re.sub(rf"\b{re.escape(k)}\b", v, s, flags=re.IGNORECASE)
    # Truncate to first two sentences for brevity
    sentences = re.split(r"(?<=[.!?])\s+", s.strip())
    short = " ".join(sentences[:2])
    if len(short) == 0:
        short = s[:300]
    return short


# ------------------------- NER: HF NER model via Inference API or spaCy fallback -------------------------

def ner_via_hf(clause_text: str, hf_token: str) -> List[Dict]:
    model_name = "dslim/bert-base-NER"
    try:
        res = hf_inference(model_name, hf_token, clause_text)
        # res typically is a list of dicts: [{'word':..., 'entity': 'I-PER', 'score':...}, ...]
        return res
    except Exception as e:
        return [{"error": f"NER API failed: {e}"}]


def ner_via_spacy(clause_text: str) -> List[Dict]:
    if nlp is None:
        return [{"error": "spaCy not available. Please install and download en_core_web_sm."}]
    doc = nlp(clause_text)
    out = []
    for ent in doc.ents:
        out.append({"text": ent.text, "label": ent.label_, "start_char": ent.start_char, "end_char": ent.end_char})
    return out


# ------------------------- Streamlit UI -------------------------

st.set_page_config(page_title="ClauseWise — Legal Document Analyzer", layout="wide")
st.title("ClauseWise — Legal Document Analyzer (Demo)")
st.markdown(
    "Upload a legal document (PDF, DOCX, TXT). The app extracts clauses, and for each clause you can simplify it or extract entities.\n\n"
    "**Important:** For best results provide a Hugging Face API token in the sidebar and enable 'Use HF Inference API'." 
)

# Sidebar: HF token
st.sidebar.header("Settings & Model Access")
use_hf = st.sidebar.checkbox("Use Hugging Face Inference API (recommended)", value=True)
hf_token = None
if use_hf:
    hf_token = st.sidebar.text_input("Hugging Face API token", type="password")
    st.sidebar.caption("Get a token at https://huggingface.co/settings/tokens and paste it here.")

uploaded_file = st.file_uploader("Upload a contract (PDF, DOCX, TXT)", type=["pdf", "docx", "txt"])

if uploaded_file is not None:
    # Save to temp file
    suffix = os.path.splitext(uploaded_file.name)[1].lower()
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name

    if suffix == ".pdf":
        text = extract_text_from_pdf(tmp_path)
    elif suffix == ".docx":
        text = extract_text_from_docx(tmp_path)
    else:
        text = extract_text_from_txt(tmp_path)

    if not text.strip():
        st.error("No text could be extracted from the document. Try a different file or ensure the PDF isn't an image-only PDF.")
    else:
        st.success("Text extracted — running heuristic clause segmentation...")
        clauses = split_into_clauses(text)
        st.sidebar.markdown(f"Detected clauses: **{len(clauses)}**")

        # Main layout: two columns
        for c in clauses:
            cid = c["id"]
            clause_text = c["text"]
            expander = st.expander(f"Clause {cid} — preview (click to expand)")
            with expander:
                st.write(clause_text)
                cols = st.columns([1, 1, 1, 2])
                if cols[0].button(f"Simplify {cid}"):
                    with st.spinner("Simplifying..."):
                        if use_hf and hf_token:
                            simplified = simplify_clause_granite(clause_text, hf_token)
                        else:
                            simplified = simple_simplify_local(clause_text)
                        st.write("**Simplified:**")
                        st.success(simplified)

                if cols[1].button(f"Extract Entities {cid}"):
                    with st.spinner("Extracting entities..."):
                        if use_hf and hf_token:
                            ner_res = ner_via_hf(clause_text, hf_token)
                            st.write(ner_res)
                        else:
                            ner_res = ner_via_spacy(clause_text)
                            st.json(ner_res)

                if cols[2].button(f"Save Clause {cid} as JSON"):
                    # Prepare simple JSON and offer download
                    payload = {"id": cid, "text": clause_text}
                    st.download_button(label="Download clause JSON", data=json.dumps(payload, indent=2), file_name=f"clause_{cid}.json", mime="application/json")

        # Offer to download entire extracted text
        st.markdown("---")
        if st.button("Download extracted text (all clauses)"):
            all_text = "\n\n".join([f"Clause {it['id']}:\n" + it['text'] for it in clauses])
            st.download_button("Download all text as .txt", all_text, file_name="extracted_contract.txt")

        # Provide a full report download option (clauses + simplified via HF if token provided)
        if use_hf and hf_token:
            if st.button("Generate full simplified report (uses Granite)"):
                report = []
                with st.spinner("Generating simplified report for all clauses — this will call the HF API for each clause..."):
                    for it in clauses:
                        s = simplify_clause_granite(it['text'], hf_token)
                        report.append({"id": it['id'], "original": it['text'], "simplified": s})
                st.success("Report ready — download below")
                st.download_button("Download simplified report (JSON)", json.dumps(report, indent=2), file_name="simplified_report.json", mime="application/json")


st.markdown("---")
st.caption("ClauseWise demo — simple educational prototype. For production use: redaction, encryption, proper model hosting (e.g., IBM watsonx or self-hosted models), UI polishing, and thorough testing are required.")

# EOF
