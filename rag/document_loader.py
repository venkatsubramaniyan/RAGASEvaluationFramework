from pathlib import Path

from pypdf import PdfReader

from rag.schemas import DocumentPage


def load_documents(
    documents_dir: Path,
) -> list[DocumentPage]:

    pdf_files = sorted(documents_dir.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(
            f"No PDF files found in {documents_dir}"
        )

    documents = []

    for pdf_path in pdf_files:
        reader = PdfReader(pdf_path)

        for page_number, page in enumerate(
            reader.pages, start=1
        ):
            text = (page.extract_text() or "").strip()

            if text:
                documents.append(
                    DocumentPage(
                        document=pdf_path.name,
                        page_number=page_number,
                        text=text,
                    )
                )

    if not documents:
        raise ValueError("No extractable document text found")

    return documents