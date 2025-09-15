# silver_labeler.py
import os, json, re
from difflib import get_close_matches

OCR_JSON = "data/ocr_extracted.json"
OUT_JSONL = "data/ner_dataset.jsonl"
DRUG_LIST_PATH = "drug_list.txt"   # optional: create and add many drug names here

# regexes & patterns
DOSAGE_RE = re.compile(r'\b\d+(\.\d+)?\s*(mg|g|mcg|μg|ml|tablet|tab|tabs|capsule|cap|units)\b', re.I)
DURATION_RE = re.compile(r'\b\d+\s*(day|days|week|weeks|month|months)\b', re.I)
FREQ_KEYWORDS = ['once','twice','daily','every','per day','bd','od','tds','q.d','qid','q8h','q12h','morning','night']

def load_drug_list(path=DRUG_LIST_PATH):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            lst = [l.strip().lower() for l in f if l.strip()]
            return lst
    # small fallback list; extend this file for better results
    return ["paracetamol","ibuprofen","amoxicillin","metformin","aspirin","cetirizine","omeprazole","azithromycin","amlodipine"]

def normalize_token(t):
    return t.lower().strip('.,;:()[]{}"\'').strip()

def ngram_drug_match(tokens, drug_list, max_ngram=4, cutoff=0.86):
    """
    Try to find best drug match using n-grams from length=max_ngram..1.
    Return list of label updates: [(start_idx, end_idx)] marking matched spans.
    """
    lowered = [normalize_token(t) for t in tokens]
    n = len(tokens)
    matches = []
    for L in range(max_ngram, 0, -1):
        for i in range(0, n - L + 1):
            phrase = " ".join(lowered[i:i+L])
            if not phrase.strip():
                continue
            # exact or fuzzy match
            if phrase in drug_list:
                matches.append((i, i+L))
                # blank out the matched tokens to avoid overlapping matches
                for k in range(i, i+L):
                    lowered[k] = ""  
            else:
                best = get_close_matches(phrase, drug_list, n=1, cutoff=cutoff)
                if best:
                    matches.append((i, i+L))
                    for k in range(i, i+L):
                        lowered[k] = ""
    return matches

def label_document(words, drug_list):
    tokens = [w['text'] for w in words]
    labels = ['O'] * len(tokens)

    # dosage
    for i, t in enumerate(tokens):
        if DOSAGE_RE.search(t):
            labels[i] = 'B-DOSAGE'

    # duration
    for i, t in enumerate(tokens):
        if DURATION_RE.search(t):
            labels[i] = 'B-DURATION'

    # frequency
    for i, t in enumerate(tokens):
        for kw in FREQ_KEYWORDS:
            if kw in t.lower():
                labels[i] = 'B-FREQUENCY'

    # drug ngram matching (prefer longer matches)
    matches = ngram_drug_match(tokens, drug_list, max_ngram=4, cutoff=0.85)
    for (start, end) in matches:
        labels[start] = 'B-DRUG'
        for j in range(start+1, end):
            labels[j] = 'I-DRUG'

    return tokens, labels

def main(ocr_json_path=OCR_JSON, out_jsonl=OUT_JSONL):
    drug_list = load_drug_list()
    with open(ocr_json_path, encoding="utf-8") as f:
        pages = json.load(f)
    out = []
    for p in pages:
        tokens, labels = label_document(p['words'], drug_list)
        out.append({"id": p['image'], "tokens": tokens, "labels": labels})
    # save as jsonl
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for item in out:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print("Saved", out_jsonl, "with", len(out), "examples")

if __name__ == "__main__":
    main()
