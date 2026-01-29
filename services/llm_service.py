import os
import json
from typing import Optional, List
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_milvus import Milvus
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
MILVUS_URI = os.getenv("MILVUS_URI")

class RAGService:
    def __init__(self):
        self.llm = ChatOpenAI(
            model="gpt-4o-mini",
            temperature=0.7,
            api_key=OPENAI_API_KEY
        )

        self.embeddings = OpenAIEmbeddings(api_key=OPENAI_API_KEY)

        self.vectorstore = Milvus(
            embedding_function=self.embeddings,
            collection_name="case_studies",
            connection_args={"uri": MILVUS_URI}
        )

        self.prompt = ChatPromptTemplate.from_template("""
            Answer the question using the context below.

            Context:
            {context}

            Question:
            {question}

            Answer:
        """)

    async def similarity_search(self, query: str, keywords: List[str], k: int = 4) -> List[Document]:
        return self.vectorstore.similarity_search(query, k=k)

    async def search_with_filter(self, query: str, filter_expr: Optional[str], k: int):
        return self.vectorstore.similarity_search_with_score(
            query,
            k=k,
            expr=filter_expr
        )

    async def ask(self, question: str, k: int = 4):
        llm_tags = await self.extract_terms(question)

        filter_expr = self.build_technology_filter(llm_tags)

        results = await self.search_with_filter(
            query=question,
            filter_expr=filter_expr,
            k=k
        )

        if not results:
            results = await self.search_with_filter(
                query=question,
                filter_expr=None,
                k=k
            )

        docs = [doc for doc, _ in results]

        context = "\n\n".join(doc.page_content for doc in docs)[:4000]

        chain = self.prompt | self.llm | StrOutputParser()

        answer = await chain.ainvoke({
            "context": context,
            "question": question
        })

        result =  {
            "answer": answer,
            "extracted_tags": llm_tags,
            "filter_expression": filter_expr,
            "sources": [
                {
                    "content": doc.page_content[:150] + "..." if len(doc.page_content) > 150 else doc.page_content,
                    "metadata": doc.metadata,
                    "score": float(score)
                }
                for doc, score in results
            ]
        }
        return result

    async def extract_terms(self, query: str) -> list:
        prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                "You extract keywords by composing meaningful technology keyword phrases strictly from the words present in the query. "
                "Do not introduce new terms or explanations. "
                "Return only valid JSON."
            ),
            (
                "human",
                "Analyze the query and identify important words and short phrases.\n\n"
                "Generate all meaningful technology keyword combinations using only those words.\n\n"
                "Rules:\n"
                "- Use only technology words already present in the query\n"
                "- Generate single-word and multi-word technology keyword phrases\n"
                "- Do not invent new technology terminology\n"
                "- Technology keywords must be relevant for search\n\n"
                "Query: {query}\n\n"
                "Return JSON only:\n"
                "Example Output:"
                "{{\n"
            '  "keywords": ["python", "AI", "LLM", "Langchain", "RAG", "RAG System", "AI system", Langchain framework]\n'
                "}}"
            )
        ])

        chain = prompt | self.llm | StrOutputParser()

        response = await chain.ainvoke({"query": query})

        try:
            return json.loads(response).get("keywords", [])
        except Exception:
            return []

    def build_technology_filter(self, technologies: List[str]) -> Optional[str]:
        if not technologies:
            return None

        expr = ' or '.join([f'technologies like "%{t}%"' for t in technologies])
        return expr
