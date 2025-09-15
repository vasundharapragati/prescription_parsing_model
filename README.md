# MediTrack Prescription Parsing 🩺

Extracts **structured drug information** (Drug, Dosage, Frequency, Duration) from prescription images.

## 🔬 Pipeline
1. OCR → Extract text from prescription (EasyOCR / Tesseract).
2. NER Model → Fine-tuned BioClinicalBERT extracts drug-related entities.
3. Streamlit App → Upload image → Get structured output + CSV download.

## 🛠 Run Locally
```bash
git clone https://github.com/<your-username>/prescription_parsing_model.git
cd prescription_parsing_model
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
