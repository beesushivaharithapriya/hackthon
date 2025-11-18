###############################################################
#  app.py — Single File Full Stack Medical Prescription System
#  FastAPI + Streamlit + Hugging Face + IBM Granite NLP
###############################################################

import json
import streamlit as st
from pip import FastAPI
from pydantic import BaseModel
from typing import List, Dict
import requests
import threading
import uvicorn

from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM


###############################
#      Load NLP Model
###############################
try:
    nlp_model = pipeline(
        "text-generation",
        model="ibm-granite/granite-4.0-h-1b",
    )
except:
    nlp_model = None  # fallback if model cannot load


###############################
#  Mocked Drug Interaction DB
###############################
DRUG_INTERACTIONS = {
    ("ibuprofen", "aspirin"): "High bleeding risk when combined.",
    ("warfarin", "amoxicillin"): "May increase warfarin levels.",
}

AGE_DOSAGE = {
    "paracetamol": {
        "child": "250 mg every 6 hours",
        "adult": "500 mg every 6 hours",
        "senior": "Reduce to 350 mg every 8 hours"
    },
    "ibuprofen": {
        "child": "200 mg every 8 hours",
        "adult": "400 mg every 8 hours",
        "senior": "Avoid high doses; max 400 mg/day"
    }
}

ALTERNATIVES = {
    "ibuprofen": ["naproxen", "paracetamol"],
    "aspirin": ["clopidogrel", "acetaminophen"]
}


###############################
#       FastAPI Backend
###############################
api = FastAPI()

class PrescriptionInput(BaseModel):
    text: str

class DrugListInput(BaseModel):
    age: int
    drugs: List[str]


def age_group(age):
    if age <= 12: return "child"
    if age >= 65: return "senior"
    return "adult"


###############################
#   NLP Drug Extraction Route
###############################
@api.post("/extract")
def extract_drug_info(data: PrescriptionInput):
    """Extract drug name, dosage, frequency using IBM Granite."""
    if not nlp_model:
        return {"error": "NLP model not loaded"}

    prompt = f"Extract drug name, dosage, and frequency from this text: {data.text}"
    res = nlp_model(prompt, max_new_tokens=60)[0]["generated_text"]

    return {"extracted": res}


###############################
# Drug Interaction Detection
###############################
@api.post("/interactions")
def check_interactions(data: DrugListInput):
    issues = []

    for d1 in data.drugs:
        for d2 in data.drugs:
            if d1 == d2:
                continue
            pair = tuple(sorted([d1.lower(), d2.lower()]))
            if pair in DRUG_INTERACTIONS:
                issues.append({
                    "drugs": pair,
                    "warning": DRUG_INTERACTIONS[pair]
                })

    return {"interactions": issues}


###############################
# Age-Specific Dosage
###############################
@api.post("/dosage")
def dosage(data: DrugListInput):
    group = age_group(data.age)
    results = {}

    for drug in data.drugs:
        d = drug.lower()
        if d in AGE_DOSAGE:
            results[drug] = AGE_DOSAGE[d].get(group, "No data available")
        else:
            results[drug] = "Unknown drug"

    return {"dosage": results}


###############################
# Alternative Medication Route
###############################
@api.post("/alternatives")
def alternatives(data: DrugListInput):
    results = {}

    for drug in data.drugs:
        d = drug.lower()
        results[drug] = ALTERNATIVES.get(d, ["No alternative found"])

    return {"alternatives": results}


###############################
#         Streamlit UI
###############################
def streamlit_ui():

    st.title("AI Medical Prescription Verification System")
    st.write("Powered by IBM Granite + Hugging Face + FastAPI")

    st.subheader("1️⃣ Extract Drug Information (NLP)")
    text = st.text_area("Paste prescription or doctor note")
    if st.button("Extract"):
        res = requests.post("http://127.0.0.1:8000/extract", json={"text": text}).json()
        st.json(res)

    st.subheader("2️⃣ Drug Interaction Checker")
    drugs_text = st.text_input("Enter drugs (comma separated)")
    age = st.number_input("Patient Age", min_value=1, max_value=120, value=30)

    if st.button("Analyze"):
        drugs = [d.strip() for d in drugs_text.split(",")]

        payload = {"age": age, "drugs": drugs}

        st.write("### Interactions")
        st.json(requests.post("http://127.0.0.1:8000/interactions", json=payload).json())

        st.write("### Dosage Recommendation")
        st.json(requests.post("http://127.0.0.1:8000/dosage", json=payload).json())

        st.write("### Alternatives")
        st.json(requests.post("http://127.0.0.1:8000/alternatives", json=payload).json())


###############################
#   Run Streamlit + FastAPI
###############################
def start_api():
    uvicorn.run(api, host="0.0.0.0", port=8000)

if __name__ == "__main__":
    # Run FastAPI in background
    threading.Thread(target=start_api, daemon=True).start()

    # Launch Streamlit UI
    streamlit_ui()
