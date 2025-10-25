import logging
from typing import Dict

from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.chat_models import ChatOllama
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
import chromadb

from config import config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class RAGSystem:
    def __init__(self):
        logger.info("Initializing RAG system...")
        
        self.embeddings = OllamaEmbeddings(
            base_url=config.OLLAMA_HOST,
            model=config.EMBED_MODEL
        )
        
        self.chroma_client = chromadb.HttpClient(
            host=config.CHROMA_HOST,
            port=config.CHROMA_PORT
        )
        
        self.vectorstore = self._load_vectorstore()
        
        self.llm = ChatOllama(
            base_url=config.OLLAMA_HOST,
            model=config.OLLAMA_MODEL,
            temperature=0.7
        )
        
        self.qa_chain = self._create_qa_chain()
        
        logger.info("RAG system initialized successfully")
    
    def _load_vectorstore(self):
        try:
            vectorstore = Chroma(
                client=self.chroma_client,
                collection_name=config.CHROMA_COLLECTION,
                embedding_function=self.embeddings
            )
            logger.info(f"Loaded vector store: {config.CHROMA_COLLECTION}")
            return vectorstore
        except Exception as e:
            logger.error(f"Error loading vector store: {e}")
            raise
    
    def _create_qa_chain(self):
        retriever = self.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": config.RETRIEVAL_K}
        )
        
        template = """You are a helpful assistant answering questions based on the provided context.
Use the following pieces of context to answer the question at the end.
If you don't know the answer based on the context, say "I don't know" - don't make up an answer.
Always be concise and specific in your answers.

Context:
{context}

Question: {question}

Helpful Answer:"""
        
        prompt = PromptTemplate(
            template=template,
            input_variables=["context", "question"]
        )
        
        qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=retriever,
            chain_type_kwargs={"prompt": prompt},
            return_source_documents=True
        )
        
        return qa_chain
    
    def query(self, question: str) -> Dict:
        logger.info(f"Processing query: {question}")
        
        try:
            result = self.qa_chain({"query": question})
            
            response = {
                "answer": result["result"],
                "sources": [
                    {
                        "content": doc.page_content[:200] + "...",
                        "metadata": doc.metadata
                    }
                    for doc in result["source_documents"]
                ]
            }
            
            logger.info("Query processed successfully")
            return response
            
        except Exception as e:
            logger.error(f"Error processing query: {e}")
            return {"error": str(e)}
    
    def interactive_mode(self):
        print("\n" + "="*50)
        print("RAG System - Interactive Mode")
        print("="*50)
        print("Type your questions (or 'quit' to exit)\n")
        
        while True:
            try:
                question = input("\nQuestion: ").strip()
                
                if question.lower() in ['quit', 'exit', 'q']:
                    print("Goodbye!")
                    break
                
                if not question:
                    continue
                
                response = self.query(question)
                
                if "error" in response:
                    print(f"\nError: {response['error']}")
                else:
                    print(f"\nAnswer: {response['answer']}")
                    print(f"\nSources used: {len(response['sources'])}")
                    
            except KeyboardInterrupt:
                print("\n\nGoodbye!")
                break
            except Exception as e:
                print(f"\nError: {e}")

if __name__ == "__main__":
    rag = RAGSystem()
    rag.interactive_mode()
