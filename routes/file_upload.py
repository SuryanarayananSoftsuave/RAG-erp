from io import BytesIO
from fastapi import HTTPException, APIRouter, File, UploadFile, Form
from langchain_milvus import Milvus
from langchain_huggingface import HuggingFaceEmbeddings
from services.document_processing import PDFProcessor
from dotenv import load_dotenv
import os

load_dotenv()

router = APIRouter(tags=["File Upload"])


MILVUS_URI = os.getenv("MILVUS_URI")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)



@router.post("/upload")
async def upload_file(
    file: UploadFile = File(...),
    title: str = Form(""),
    domain: str = Form(""),
    technologies: str = Form("")
):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files allowed")

    try:
        pdf_bytes = BytesIO(await file.read())
        service = PDFProcessor()
        documents = service.process_pdf_bytes(
            filename=file.filename,
            title=title,
            domain=domain,
            technologies=technologies,
            pdf_bytes=pdf_bytes
        )

        if not documents:
            raise HTTPException(status_code=400, detail="No content extracted from PDF")

        collection_name = f"{domain}_case_studies"
        vectorstore = Milvus(
            embedding_function=embeddings,
            collection_name=collection_name,
            connection_args={"uri": MILVUS_URI},
            auto_id=True
        )

        vectorstore.add_documents(documents)

        return {
            "message": "File uploaded successfully",
            "file_name": file.filename,
            "title": title,
            "chunk_count": len(documents),
            "technologies": technologies,
            "domain": domain,
            "collection_name": collection_name
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Processing error: {str(e)}"
        )
