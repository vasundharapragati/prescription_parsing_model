# inference_ner.py
from transformers import pipeline

def load_pipeline():
    # ✅ use local path instead of HuggingFace Hub
    model_dir = "models/ner_model"  
    nlp = pipeline(
        "token-classification",
        model=model_dir,
        tokenizer=model_dir,
        aggregation_strategy="simple"
    )
    return nlp

if __name__ == "__main__":
    predictor = load_pipeline()
    # quick test
    tokens = ["Take", "Paracetamol", "500mg", "twice", "daily"]
    preds = predictor(tokens)
    print(preds)
