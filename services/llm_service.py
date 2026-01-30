import os
import json
from typing import Optional, List
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_milvus import Milvus
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
MILVUS_URI = os.getenv("MILVUS_URI")

class RAGService:
    def __init__(self):
        self.llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            temperature=0.7,
            api_key=GEMINI_API_KEY
        )

        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

        self.vectorstores = {}

        self.prompt = ChatPromptTemplate.from_template("""
            Answer the question using the context below.

            Context:
            {context}

            Question:
            {question}

            Answer:
        """)

    def get_vectorstore(self, collection_name: str):
        if collection_name not in self.vectorstores:
            self.vectorstores[collection_name] = Milvus(
                embedding_function=self.embeddings,
                collection_name=collection_name,
                connection_args={"uri": MILVUS_URI}
            )
        return self.vectorstores[collection_name]

    def get_collections_by_domain(self, domains: List[str]) -> List[str]:
        if not domains:
            return []
        
        collections = []
        for domain in domains:
            collection_name = f"{domain}_case_studies"
            collections.append(collection_name)
        
        return collections

    def build_technology_filter(self, technologies: list[str]) -> str | None:
        if not technologies:
            return None

        conditions = [
            f'technologies like "%{tech.title()}%"'
            for tech in technologies
        ]
        return " or ".join(conditions)
    

    async def search_in_collection(
        self, 
        collection_name: str, 
        question: str, 
        filter_expr: Optional[str],
        k: int = 4
    ):
        try:
            vectorstore = self.get_vectorstore(collection_name)

            if filter_expr:
                results = vectorstore.similarity_search_with_score(
                    question,
                    k=k,
                    expr=filter_expr
                )
            else:
                results = vectorstore.similarity_search_with_score(
                    question,
                    k=k
                )
            
            formatted_results = []
            for doc, score in results:
                formatted_results.append({
                    'doc': doc,
                    'score': score,
                    'collection': collection_name
                })
            
            return formatted_results
        except Exception as e:
            print(f"Error searching collection {collection_name}: {str(e)}")
            return []

    async def ask(self, question: str, k: int = 4):
        llm_tags = await self.extract_terms(question)
        domain = llm_tags.get("domain", [])
        technologies = llm_tags.get("technologies", [])

        collections_to_search = self.get_collections_by_domain(domain)
        
        if not collections_to_search:
            collections_to_search = ["case_studies"]
        
        filter_expr = self.build_technology_filter(technologies)
        
        all_results = []
        
        for collection_name in collections_to_search:
            results = await self.search_in_collection(
                collection_name=collection_name,
                question=question,
                filter_expr=filter_expr,
                k=k
            )
            all_results.extend(results)
        
        if not all_results and filter_expr:
            for collection_name in collections_to_search:
                results = await self.search_in_collection(
                    collection_name=collection_name,
                    question=question,
                    filter_expr=None,
                    k=k
                )
                all_results.extend(results)
        
        all_results = sorted(all_results, key=lambda x: x['score'], reverse=True)[:k]
        
        if not all_results:
            return {
                "answer": "No relevant documents found.",
                "extracted_tags": llm_tags,
                "filter_expression": filter_expr,
                "sources": []
            }
        
        docs = [item['doc'] for item in all_results]
        
        context = "\n\n".join(doc.page_content for doc in docs)[:4000]

        chain = self.prompt | self.llm | StrOutputParser()

        answer = await chain.ainvoke({
            "context": context,
            "question": question
        })

        result = {
            "answer": answer,
            "extracted_tags": llm_tags,
            "filter_expression": filter_expr,
            "sources": [
                {
                    "content": item['doc'].page_content[:150] + "..." if len(item['doc'].page_content) > 150 else item['doc'].page_content,
                    "metadata": item['doc'].metadata,
                    "score": float(item['score']),
                    "collection": item['collection']
                }
                for item in all_results
            ]
        }
        return result

    async def extract_terms(self, query: str) -> dict:
        prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                "You extract technology keywords, composion of technology keywords and classify the query into domains. "
                "Use only words present in the query for technologies. "
                "Do not invent new technology terms. "
                "Domains must be selected only from the allowed list. "
                "Respond with valid JSON only."
            ),
            (
                "human",
                "Analyze the query and perform the following tasks:\n\n"
                "1. Identify technology-related words and composion of technology keywords in the query.\n"
                "2. Generate meaningful single-word and multi-word technology keyword combinations using only those words.\n"
                "3. Identify the relevant domain(s) for the query.\n\n"
                "Rules for technologies:\n"
                "- Use only technology words already present in the query\n"
                "- Generate both single-word and multi-word combinations when meaningful\n"
                "- Do not invent new technology terminology\n\n"
                "Rules for domain:\n"
                "- Choose one or more domains only from the following list:\n"
                '  ["Security", "AI", "Migration"]\n'
                "- Do not invent new domains\n\n"
                "Query: {query}\n\n"
                "Return JSON only in the following format:\n"
                "{{\n"
                '  "domain": ["AI"],\n'
                '  "technologies": ["RAG", "AI", "RAG AI system"]\n'
                "}}"
            )
        ])

        chain = prompt | self.llm | StrOutputParser()

        response = await chain.ainvoke({"query": query})

        try:
            clean_response = response.strip()
            if clean_response.startswith("```json"):
                clean_response = clean_response[7:]
            if clean_response.startswith("```"):
                clean_response = clean_response[3:]
            if clean_response.endswith("```"):
                clean_response = clean_response[:-3]
            clean_response = clean_response.strip()
            
            parsed = json.loads(clean_response)
            return {
                "domain": parsed.get("domain", []),
                "technologies": parsed.get("technologies", [])
            }
        except Exception as e:
            print(f"Error parsing LLM response: {str(e)}")
            return {"domain": [], "technologies": []}