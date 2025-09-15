# extract_ocr.py
import os
import json
from PIL import Image
import easyocr

DATA_DIR = "data"   # folder containing your 100 image files
OUT_PATH = os.path.join(DATA_DIR, "ocr_extracted.json")

def is_image_file(fname):
    return fname.lower().endswith((".png", ".jpg", ".jpeg", ".tiff", ".bmp"))

def run_ocr_on_folder(data_dir=DATA_DIR, out_path=OUT_PATH, lang_list=['en']):
    reader = easyocr.Reader(lang_list, gpu=False)  # set gpu=True if you have a GPU and torch+CUDA installed
    results = []
    files = sorted([f for f in os.listdir(data_dir) if is_image_file(f)])
    for i, fname in enumerate(files):
        path = os.path.join(data_dir, fname)
        print(f"[{i+1}/{len(files)}] OCR -> {fname}")
        try:
            res = reader.readtext(path)  # list of (bbox, text, conf)
        except Exception as e:
            print(" EasyOCR error for", fname, "->", e)
            continue
        words = []
        for bbox, text, conf in res:
            # convert bbox to four points of ints
            bbox_int = [[int(p[0]), int(p[1])] for p in bbox]
            words.append({"text": text, "bbox": bbox_int, "conf": float(conf)})
        results.append({"image": fname, "words": words})
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print("Saved OCR JSON to", out_path)

if __name__ == "__main__":
    run_ocr_on_folder()
