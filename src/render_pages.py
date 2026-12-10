import fitz
import pathlib

# Input PDF folder
pdf_folder = pathlib.Path("data/raw")

# Output folder
output_folder = pathlib.Path("data/pages")
output_folder.mkdir(parents=True, exist_ok=True)

for pdf in sorted(pdf_folder.glob("*.pdf")):

    doc = fitz.open(pdf)

    page = doc[0]

    # Remove timestamp from filename
    name = pdf.stem.split("_", 1)[1]

    # Convert PDF page into image
    pix = page.get_pixmap(dpi=220)

    # Save PNG
    image_path = output_folder / f"{name}.png"
    pix.save(image_path)

    # Extract text
    text = page.get_text("text")

    # Save extracted text
    text_path = output_folder / f"{name}.txt"
    text_path.write_text(text, encoding="utf-8")

    print(
        f"{name}: "
        f"{page.rect.width:.0f} x {page.rect.height:.0f} pt, "
        f"{len(text)} characters"
    )

    doc.close()

print("\nPDF rendering completed!")