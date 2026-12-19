
import pymupdf


def extract_text_from_pdf(pdf_bytes):
    """
    Extract text from a PDF, page by page.
    """

    document = pymupdf.open(
        stream=pdf_bytes,
        filetype="pdf"
    )

    pages = []

    for page_number, page in enumerate(document, start=1):

        page_text = page.get_text("text", sort=True).strip()

        if page_text:
            pages.append({
                "page": page_number,
                "text": page_text
            })

    document.close()

    return pages


def create_chunks(pages, chunk_size=1200, overlap=150):
    """
    Split course content into overlapping chunks.
    """

    chunks = []

    for page in pages:

        text = page["text"]
        start = 0

        while start < len(text):

            end = start + chunk_size
            chunk_text = text[start:end].strip()

            if chunk_text:
                chunks.append({
                    "page": page["page"],
                    "text": chunk_text
                })

            if end >= len(text):
                break

            start = end - overlap

    return chunks
