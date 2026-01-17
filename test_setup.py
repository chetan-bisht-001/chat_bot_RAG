from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI

emb = HuggingFaceEmbeddings(model_name="jinaai/jina-embeddings-v4")
print("✅ Embeddings OK")

llm = ChatGoogleGenerativeAI(model="gemini-1.5-pro")
print("✅ Gemini OK")
