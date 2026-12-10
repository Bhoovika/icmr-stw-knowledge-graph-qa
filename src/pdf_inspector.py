import fitz
import pathlib

pdf_folder = pathlib.Path("data/raw")

for pdf in sorted(pdf_folder.glob("*.pdf")):

    doc = fitz.open(pdf)

    rows = [
        (len(page.get_text().strip()),
         len(page.get_images()))
        for page in doc
    ]

    low = sum(
        1 for chars, _ in rows
        if chars < 200
    )

    print(
        f"{pdf.name}: "
        f"{len(doc)} pages, "
        f"{low} with little text"
    )