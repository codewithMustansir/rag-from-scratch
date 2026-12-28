# This module provides functionality to load documents from a specified directory, supporting text, markdown, and PDF files. It can extract text from PDFs using PyMuPDF and perform OCR on scanned PDFs using Tesseract if necessary.
from pathlib import Path

SUPPORTED_EXTENSIONS = {".md", ".txt", ".pdf"}

# Tesseract installation path on this Windows machine changet it if necessary according to your installation.
TESSERACT_PATH = Path(
    r"C:\Users\AM PC\AppData\Local\Programs\Tesseract-OCR\tesseract.exe"
)

#define a function to extract text from PDF files, using PyMuPDF for text extraction and Tesseract for OCR if needed.
def _extract_pdf(path: Path) -> str:
    try:
        import pymupdf
    except ImportError as exc:
        raise RuntimeError(
            "PDF support requires PyMuPDF. Install dependencies with `uv sync`."
        ) from exc

    pages = []

    with pymupdf.open(path) as pdf:
        for page in pdf:
            text = page.get_text("text").strip()

            #if no text is extracted, attempt OCR using Tesseract
            #if not installed, raise an error prompting the user to install pytesseract and Pillow.
            if not text:
                try:
                    import io
                    import pytesseract
                    from PIL import Image

                    if TESSERACT_PATH.exists():
                        pytesseract.pytesseract.tesseract_cmd = str(
                            TESSERACT_PATH
                        )
                    #create a pixmap of the page at double resolution for better OCR accuracy, convert it to an image, and then use pytesseract to extract text from the image.
                    pix = page.get_pixmap(
                        matrix=pymupdf.Matrix(2, 2),
                        alpha=False,
                    )
                    #image is created from the pixmap bytes using Pillow's Image module, and pytesseract is used to extract text from the image.
                    image = Image.open(
                        io.BytesIO(pix.tobytes("png"))
                    )
                    #use pytesseract to extract text from the image, specifying English as the language, and strip any leading or trailing whitespace from the extracted text.
                    text = pytesseract.image_to_string(
                        image,
                        lang="eng",
                    ).strip()

                except ImportError as exc:
                    raise RuntimeError(
                        "OCR requires pytesseract and Pillow. "
                        "Install them with `uv add pytesseract pillow`."
                    ) from exc

                except Exception as exc:
                    raise RuntimeError(
                        f"OCR failed on page {page.number + 1} "
                        f"of {path.name}: {exc}"
                    ) from exc

            if text:
                pages.append(
                    f"\n[Page {page.number + 1}]\n{text}"
                )

    return "\n".join(pages).strip()

#function to load documents from a specified directory, filtering by supported file extensions and extracting text from each document.
def load_documents(data_dir: str | Path) -> list[dict]:
    root = Path(data_dir)

    if not root.exists():
        raise FileNotFoundError(
            f"Documents directory not found: {root}"
        )

    documents = []

    #iterate through all files in the directory and its subdirectories, filtering by supported file extensions and extracting text from each document.
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue

        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue

        if path.suffix.lower() == ".pdf":
            text = _extract_pdf(path)
        else:
            text = path.read_text(encoding="utf-8").strip()

        if text:
            documents.append(
                {
                    "source": path.name,
                    "text": text,
                }
            )

    return documents