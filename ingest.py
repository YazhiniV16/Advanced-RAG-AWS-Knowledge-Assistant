
import os
import pymupdf

documents = []

# Load TXT file
txt_path = "documents/aws_notes.txt"

with open(txt_path, "r", encoding="utf-8") as file:
    text = file.read()

    documents.append({
        "text": text,
        "source": "aws_notes.txt"
    })


# Load PDF file
pdf_path = "documents/aws_documentation.pdf"

if os.path.exists(pdf_path):

    pdf = pymupdf.open(pdf_path)

    for page_number, page in enumerate(pdf, start=1):

        page_text = page.get_text()

        if page_text.strip():
            documents.append({
                "text": page_text,
                "source": "aws_documentation.pdf",
                "page": page_number
            })

    pdf.close()


# Display extracted documents
print("Document loading completed!")
print("--------------------------------")

for document in documents:
    print("Source:", document["source"])
    print("Text:", document["text"][:200])
    print("--------------------------------")

print("Total document sections:", len(documents))
