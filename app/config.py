import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://ollama:11434")
    OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
    EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
    
    CHROMA_HOST = os.getenv("CHROMA_HOST", "chromadb")
    CHROMA_PORT = int(os.getenv("CHROMA_PORT", 8000))
    CHROMA_COLLECTION = os.getenv("CHROMA_COLLECTION", "rag_collection")
    
    CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 1000))
    CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 200))
    RETRIEVAL_K = int(os.getenv("RETRIEVAL_K", 3))
    
    DOCUMENTS_DIR = "/documents"
    CHROMA_PERSIST_DIR = "/data/chroma"

config = Config()
