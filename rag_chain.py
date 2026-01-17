import os
import requests
from bs4 import BeautifulSoup

from langchain_openai import ChatOpenAI
from langchain_community.embeddings import JinaEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.http.models import VectorParams, Distance

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser

from config import *


# ---------------- Google Doc Loader ----------------
def normalize_gdoc_url(gdoc_url: str) -> str:
    doc_id = gdoc_url.split("/d/")[1].split("/")[0]
    return f"https://docs.google.com/document/d/{doc_id}/export?format=html"


def load_google_doc_text(gdoc_url: str) -> str:
    url = normalize_gdoc_url(gdoc_url)
    response = requests.get(url, timeout=20, headers={"User-Agent": "Mozilla/5.0"})
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")
    text = soup.get_text(separator="\n").strip()

    if len(text) < 100:
        raise RuntimeError("Document is empty or not accessible")

    return text


# ---------------- Confidence ----------------
def compute_confidence(scores):
    if not scores:
        return 0

    sims = [1 / (1 + s) for s in scores]
    avg = sum(sims) / len(sims)
    return min(95, max(30, int(avg * 100)))


# ---------------- Main Builder ----------------
def create_rag_chain(gdoc_url: str):
    # Load doc
    text = load_google_doc_text(gdoc_url)

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=80)
    documents = splitter.create_documents([text])

    embeddings = JinaEmbeddings(
        jina_api_key=JINA_API_KEY,
        model_name="jina-embeddings-v4"
    )

    # Qdrant
    client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
    doc_id = gdoc_url.split("/d/")[1].split("/")[0]
    collection = f"gdoc_{doc_id}"

    client.recreate_collection(
        collection_name=collection,
        vectors_config=VectorParams(size=2048, distance=Distance.COSINE)
    )

    vectorstore = QdrantVectorStore(
        client=client,
        collection_name=collection,
        embedding=embeddings
    )
    vectorstore.add_documents(documents)

    # Groq LLM
    llm = ChatOpenAI(
        model="llama-3.1-8b-instant",
        temperature=0.2,
        api_key=os.getenv("GROQ_API_KEY"),
        base_url="https://api.groq.com/openai/v1"
    )

    # Rephrase prompt
    rephrase_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "Rewrite the question as a standalone question."),
            MessagesPlaceholder("chat_history"),
            ("human", "{question}")
        ]
    )

    rephrase_chain = rephrase_prompt | llm | StrOutputParser()

    # Answer prompt
    answer_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Answer ONLY using the context. "
                "If the answer is not present, say exactly:\n"
                "'This information isn’t in the document.'"
            ),
            MessagesPlaceholder("chat_history"),
            ("human", "{question}"),
            ("system", "Context:\n{context}")
        ]
    )

    def rag_invoke(inputs):
        # last 5 turns
        history = inputs["chat_history"][-5:]

        # rephrase
        question = rephrase_chain.invoke(
            {"question": inputs["question"], "chat_history": history}
        )

        # retrieve
        results = vectorstore.similarity_search_with_score(question, k=4)

        if not results:
            return {"answer": "This information isn’t in the document.", "confidence": 0}

        context = "\n\n".join(doc.page_content for doc, _ in results)
        confidence = compute_confidence([score for _, score in results])

        answer = (answer_prompt | llm | StrOutputParser()).invoke(
            {
                "question": question,
                "context": context,
                "chat_history": history
            }
        )

        if "isn’t in the document" in answer:
            confidence = 0

        return {"answer": answer, "confidence": confidence}

    return rag_invoke
