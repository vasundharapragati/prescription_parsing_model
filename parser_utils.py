from transformers import pipeline
import re

MODEL_DIR = "models/ner_model"
nlp = None

def load_model():
    global nlp
    if nlp is None:
        nlp = pipeline("token-classification", model=MODEL_DIR, tokenizer=MODEL_DIR, aggregation_strategy="simple")
    return nlp

def parse_prescription(text):
    """
    Returns a dict with keys: Drug, Dosage, Frequency, Duration (each a list)
    """
    model = load_model()
    ents = model(text)
    result = {"Drug": [], "Dosage": [], "Frequency": [], "Duration": []}
    for e in ents:
        label = e.get("entity_group") or e.get("entity")
        word = e['word']
        lab = label.upper().replace("-", "_")
        if "DRUG" in label.upper():
            result["Drug"].append(word)
        elif "DOSAGE" in label.upper():
            result["Dosage"].append(word)
        elif "FREQ" in label.upper() or "FREQUENCY" in label.upper():
            result["Frequency"].append(word)
        elif "DURATION" in label.upper():
            result["Duration"].append(word)
    # fallback heuristics if fields empty
    if not result["Dosage"]:
        m = re.search(r'\b\d+(\.\d+)?\s*(mg|g|ml|mcg|tablet|tab|caps)\b', text, re.I)
        if m:
            result["Dosage"].append(m.group(0))
    return result
