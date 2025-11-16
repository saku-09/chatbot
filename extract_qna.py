import re
import json
from PyPDF2 import PdfReader

PDF_PATH = "data/BOT DataSet.pdf"
OUTPUT_JSON = "data/bot_dataset.json"

def extract_qna_from_pdf(pdf_path):
    reader = PdfReader(pdf_path)
    text = ""

    # Merge all pages text
    for page in reader.pages:
        text += page.extract_text() + "\n"

    # Pattern for Q&A like:
    # Q1. What is X?
    # A1. It means Y.
    qna_pattern = r"Q\d+\.\s*(.*?)\s*A\d+\.\s*(.*?)\s*(?=Q\d+\.|$)"

    matches = re.findall(qna_pattern, text, re.DOTALL)

    qna_list = []
    for q, a in matches:
        question = " ".join(q.split())
        answer = " ".join(a.split())

        qna_list.append({
            "question": question.strip(),
            "answer": answer.strip()
        })

    return qna_list

if __name__ == "__main__":
    qna_data = extract_qna_from_pdf(PDF_PATH)

    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(qna_data, f, indent=2, ensure_ascii=False)

    print(f"✅ Extracted {len(qna_data)} Q&A pairs")
    print(f"📁 Saved to {OUTPUT_JSON}")
