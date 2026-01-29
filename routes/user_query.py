from fastapi import APIRouter
from services.llm_service import RAGService

router = APIRouter(tags=["User Query"])

@router.post("/query")
async def query(query:str):
    service = RAGService()
    result = await service.ask(query)
    return result
