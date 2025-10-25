import logging
from pathlib import Path
from typing import List

from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
import chromadb

from config import config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DocumentIngester:
    def __init__(self):
        self.embeddings = OllamaEmbeddings(
            base_url=config.OLLAMA_HOST,
            model=config.EMBED_MODEL
        )
        
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.CHUNK_SIZE,
            chunk_overlap=config.CHUNK_OVERLAP,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
        
        self.chroma_client = chromadb.HttpClient(
            host=config.CHROMA_HOST,
            port=config.CHROMA_PORT
        )
    
    def load_documents(self) -> List:
        logger.info(f"Loading documents from {config.DOCUMENTS_DIR}")
        documents = []
        docs_path = Path(config.DOCUMENTS_DIR)
        
        if not docs_path.exists():
            logger.error(f"Documents directory not found: {config.DOCUMENTS_DIR}")
            return documents
        
        pdf_files = list(docs_path.glob("**/*.pdf"))
        for pdf_file in pdf_files:
            logger.info(f"Loading PDF: {pdf_file.name}")
            loader = PyPDFLoader(str(pdf_file))
            documents.extend(loader.load())
        
        text_files = list(docs_path.glob("**/*.txt")) + list(docs_path.glob("**/*.md"))
        for text_file in text_files:
            logger.info(f"Loading text file: {text_file.name}")
            loader = TextLoader(str(text_file))
            documents.extend(loader.load())
        
        logger.info(f"Loaded {len(documents)} documents")
        return documents
    
    def split_documents(self, documents: List) -> List:
        logger.info("Splitting documents into chunks...")
        chunks = self.text_splitter.split_documents(documents)
        logger.info(f"Created {len(chunks)} chunks")
        return chunks
    
    def create_vectorstore(self, chunks: List):
        logger.info("Creating vector store in ChromaDB...")
        
        try:
            vectorstore = Chroma.from_documents(
                documents=chunks,
                embedding=self.embeddings,
                collection_name=config.CHROMA_COLLECTION,
                client=self.chroma_client
            )
            
            logger.info(f"Successfully created vector store with {len(chunks)} chunks")
            return vectorstore
            
        except Exception as e:
            logger.error(f"Error creating vector store: {e}")
            raise
    
    def ingest(self):
        logger.info("Starting document ingestion pipeline...")
        
        documents = self.load_documents()
        if not documents:
            logger.warning("No documents found to ingest")
            return
        
        chunks = self.split_documents(documents)
        self.create_vectorstore(chunks)
        
        logger.info("Document ingestion completed successfully!")

if __name__ == "__main__":
    ingester = DocumentIngester()
    ingester.ingest()
