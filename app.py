import streamlit as st
import pandas as pd
from ocr_utils import extract_text
from parser_utils import parse_prescription

st.set_page_config(page_title="MediTrack Prescription Parser", layout="wide")

st.title("📄 MediTrack: Prescription Parsing Model")
st.write("Upload a prescription image to extract drug information.")

# Upload image
uploaded_file = st.file_uploader("Upload a prescription image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    # Display uploaded image
    st.image(uploaded_file, caption="Uploaded Prescription", use_column_width=True)
    st.success("File uploaded successfully!")

    # Step 1: OCR
    st.subheader("📑 OCR Extracted Text")
    ocr_text = extract_text(uploaded_file.read())
    st.text(ocr_text)

    # Step 2: Parse Prescription
    st.subheader("🔍 Parsed Prescription")
    parsed_data = parse_prescription(ocr_text)
    st.write(parsed_data)  # Quick view as dict

    # Optional: show in table for better readability
    df = pd.DataFrame({k: v if v else ["-"] for k, v in parsed_data.items()})
    st.dataframe(df)

    # Step 3: Download results
    csv = df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="💾 Download parsed results as CSV",
        data=csv,
        file_name="parsed_prescription.csv",
        mime="text/csv"
    )
