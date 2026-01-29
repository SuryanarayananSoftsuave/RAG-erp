from io import BytesIO
from typing import List
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

class PDFProcessor:
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )

    def load_pdf_from_bytes(
        self,
        pdf_bytes: BytesIO,
        filename: str,
        title: str,
        technologies: str
    ) -> List[Document]:
        reader = PdfReader(pdf_bytes)
        documents = []

        for i, page in enumerate(reader.pages):
            text = page.extract_text()
            if not text:
                continue

            doc = Document(
                page_content=text,
                metadata={
                    "source": filename,
                    "page": i + 1,
                    "title": title,
                    "technologies": technologies
                }
            )
            documents.append(doc)

        return documents

    def chunk_documents(self, documents: List[Document]) -> List[Document]:
        return self.text_splitter.split_documents(documents)

    def process_pdf_bytes(
        self,
        filename: str,
        title: str,
        technologies: str,
        pdf_bytes: BytesIO
    ) -> List[Document]:
        documents = self.load_pdf_from_bytes(
            pdf_bytes=pdf_bytes,
            filename=filename,
            title=title,
            technologies=technologies
        )
        return self.chunk_documents(documents)
