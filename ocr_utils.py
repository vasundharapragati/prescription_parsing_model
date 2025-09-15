import easyocr

def extract_text(image_bytes):
    reader = easyocr.Reader(['en'])
    result = reader.readtext(image_bytes, detail=0)
    return " ".join(result)
