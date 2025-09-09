import chromadb
import uuid
import os
from typing import List, Dict, Any
import PyPDF2
from docx import Document
from bs4 import BeautifulSoup
from sentence_transformers import SentenceTransformer
import openai

class RAGSystem:
    def __init__(self):
        self.client = chromadb.PersistentClient(path="./chroma_db")
        self.collection = self.client.get_or_create_collection("documents")
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        openai.api_key = os.getenv("OPENAI_API_KEY", "your-api-key-here")
        self.documents = {}
    
    async def process_document(self, file_path: str, filename: str) -> str:
        doc_id = str(uuid.uuid4())
        text_content = self._extract_text(file_path, filename)
        chunks = self._split_text(text_content)
        for i, chunk in enumerate(chunks):
            chunk_id = f"{doc_id}_{i}"
            embedding = self.embedding_model.encode([chunk]).tolist()[0]
            
            self.collection.add(
                embeddings=[embedding],
                documents=[chunk],
                metadatas=[{
                    "doc_id": doc_id,
                    "filename": filename,
                    "chunk_index": i
                }],
                ids=[chunk_id]
            )
        self.documents[doc_id] = {
            "filename": filename,
            "chunks": len(chunks),
            "file_path": file_path
        }
        
        return doc_id
    
    def _extract_text(self, file_path: str, filename: str) -> str:
        text = ""
        
        try:
            if filename.lower().endswith('.pdf'):
                with open(file_path, 'rb') as file:
                    pdf_reader = PyPDF2.PdfReader(file)
                    for page in pdf_reader.pages:
                        text += page.extract_text() + "\n"
            
            elif filename.lower().endswith('.docx'):
                doc = Document(file_path)
                for paragraph in doc.paragraphs:
                    text += paragraph.text + "\n"

            elif filename.lower().endswith('.txt'):
                with open(file_path, 'r', encoding='utf-8') as file:
                    text = file.read()
            
            else:
                raise ValueError(f"Unsupported file type: {filename}")
        except Exception as e:
            raise ValueError(f"Error extracting text from {filename}: {str(e)}")
        return text
    
    def _split_text(self, text: str, chunk_size: int = 1000) -> List[str]:
        words = text.split()
        chunks = []
        
        for i in range(0, len(words), chunk_size):
            chunk = " ".join(words[i:i + chunk_size])
            chunks.append(chunk)
        
        return chunks
    
    async def query(self, question: str) -> Dict[str, Any]:
        question_embedding = self.embedding_model.encode([question]).tolist()[0]
        results = self.collection.query(
            query_embeddings=[question_embedding],
            n_results=3
        )
        context_chunks = results['documents'][0] if results['documents'] else []
        metadatas = results['metadatas'][0] if results['metadatas'] else []
        
        if not context_chunks:
            return {
                "answer": "No relevant documents found.",
                "sources": [],
                "context_used": False
            }
        context = "\n\n".join(context_chunks)
        try:
            response = openai.ChatCompletion.create(
                model="gpt-3.5-turbo",
                messages=[
                    {
                        "role": "system",
                        "content": "You are a helpful assistant that answers questions based on the provided context. Always cite the source documents when possible."
                    },
                    {
                        "role": "user",
                        "content": f"Context:\n{context}\n\nQuestion: {question}\n\nPlease answer the question based on the context above."
                    }
                ],
                max_tokens=500,
                temperature=0.7
            )
            
            answer = response.choices[0].message.content
            
        except Exception as e:
            answer = f"Based on the available documents: {context[:500]}..."
        sources = []
        for metadata in metadatas:
            sources.append({
                "filename": metadata.get("filename", "Unknown"),
                "doc_id": metadata.get("doc_id", "Unknown")
            })
        
        return {
            "answer": answer,
            "sources": sources,
            "context_used": True,
            "retrieved_chunks": len(context_chunks)
        }
    
    def get_documents(self) -> List[Dict[str, Any]]:
        """Get list of all processed documents"""
        docs_list = []
        for doc_id, metadata in self.documents.items():
            docs_list.append({
                "doc_id": doc_id,
                "filename": metadata["filename"],
                "chunks": metadata["chunks"]
            })
        return docs_list
