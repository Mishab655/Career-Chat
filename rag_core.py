import os
from typing import Dict, Any

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

# Ensure API Key is loaded
from dotenv import load_dotenv
load_dotenv()

class RAGChatbot:
    def __init__(self, data_dir: str = "data"):
        self.data_dir = data_dir
        self.vector_store = None
        self.llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.3)
        self.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        self.rag_chain = None
        
        self._initialize_system()

    def _initialize_system(self):
        """Loads documents, builds FAISS index, and sets up the RAG chain."""
        documents = self._load_documents()
        if not documents:
            print("Warning: No documents found in data directory.")
            return

        # Split documents
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
        splits = text_splitter.split_documents(documents)

        # Build FAISS vector store
        print(f"Building FAISS vector store with {len(splits)} chunks...")
        self.vector_store = FAISS.from_documents(splits, self.embeddings)

        # Configure retriever (return top 7 as per requirements)
        retriever = self.vector_store.as_retriever(search_kwargs={"k": 7})

        # Removed history-aware retriever setup

        qa_system_prompt = (
            "You are a helpful career guidance assistant for Data Science and Machine Learning. "
            "Use the following pieces of retrieved context to answer the question. "
            "If you don't know the answer, say that you don't know based on the context. "
            "Keep your answers concise and informative.\n\n"
            "{context}"
        )
        qa_prompt = ChatPromptTemplate.from_messages([
            ("system", qa_system_prompt),
            ("human", "{input}"),
        ])
        
        question_answer_chain = create_stuff_documents_chain(self.llm, qa_prompt)
        
        self.rag_chain = create_retrieval_chain(retriever, question_answer_chain)
        print("RAG System Initialized.")

    def _load_documents(self):
        """Loads all PDF files from the data directory."""
        documents = []
        if not os.path.exists(self.data_dir):
            os.makedirs(self.data_dir)
            
        for file in os.listdir(self.data_dir):
            if file.endswith(".pdf"):
                file_path = os.path.join(self.data_dir, file)
                print(f"Loading {file_path}")
                loader = PyPDFLoader(file_path)
                documents.extend(loader.load())
        return documents

    def ask(self, query: str) -> Dict[str, Any]:
        """Ask a question and return the answer."""
        if not self.rag_chain:
            return {"answer": "The RAG system is not initialized. Please ensure data is loaded."}
        
        response = self.rag_chain.invoke({"input": query})
        
        answer = response.get("answer", "")
        
        return {
            "answer": answer
        }

# Global instance for FastAPI to use
rag_bot = RAGChatbot()
