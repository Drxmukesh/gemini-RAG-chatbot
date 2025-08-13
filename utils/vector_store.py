import pinecone
import chromadb
from chromadb.config import Settings
import streamlit as st
from typing import List, Dict, Any, Optional
from config.settings import Config
import uuid
import json

class VectorStore:
    def __init__(self, use_pinecone: bool = False):
        self.use_pinecone = use_pinecone
        
        if use_pinecone:
            self._init_pinecone()
        else:
            self._init_chromadb()
    
    def _init_pinecone(self):
        """Initialize Pinecone vector database"""
        try:
            if not Config.PINECONE_API_KEY:
                st.error("Please set your PINECONE_API_KEY in the .env file")
                return
            
            pinecone.init(
                api_key=Config.PINECONE_API_KEY,
                environment=Config.PINECONE_ENVIRONMENT
            )
            
            # Create index if it doesn't exist
            if Config.PINECONE_INDEX_NAME not in pinecone.list_indexes():
                pinecone.create_index(
                    Config.PINECONE_INDEX_NAME,
                    dimension=Config.EMBEDDING_DIMENSION,
                    metric="cosine"
                )
            
            self.index = pinecone.Index(Config.PINECONE_INDEX_NAME)
            
        except Exception as e:
            st.error(f"Error initializing Pinecone: {str(e)}")
            self.use_pinecone = False
            self._init_chromadb()
    
    def _init_chromadb(self):
        """Initialize ChromaDB as fallback"""
        try:
            self.client = chromadb.PersistentClient(path="./chroma_db")
            self.collection = self.client.get_or_create_collection(
                name="rag_documents",
                metadata={"hnsw:space": "cosine"}
            )
        except Exception as e:
            st.error(f"Error initializing ChromaDB: {str(e)}")
    
    def add_documents(self, texts: List[str], metadatas: List[Dict], embeddings: List[List[float]]):
        """Add documents to vector store"""
        try:
            if self.use_pinecone:
                self._add_to_pinecone(texts, metadatas, embeddings)
            else:
                self._add_to_chromadb(texts, metadatas, embeddings)
        except Exception as e:
            st.error(f"Error adding documents: {str(e)}")
    
    def _add_to_pinecone(self, texts: List[str], metadatas: List[Dict], embeddings: List[List[float]]):
        """Add documents to Pinecone"""
        vectors = []
        for i, (text, metadata, embedding) in enumerate(zip(texts, metadatas, embeddings)):
            vector_id = str(uuid.uuid4())
            metadata['text'] = text
            vectors.append((vector_id, embedding, metadata))
        
        self.index.upsert(vectors)
    
    def _add_to_chromadb(self, texts: List[str], metadatas: List[Dict], embeddings: List[List[float]]):
        """Add documents to ChromaDB"""
        ids = [str(uuid.uuid4()) for _ in texts]
        
        self.collection.add(
            documents=texts,
            metadatas=metadatas,
            embeddings=embeddings,
            ids=ids
        )
    
    def search(self, query_embedding: List[float], top_k: int = 5) -> List[Dict]:
        """Search for similar documents"""
        try:
            if self.use_pinecone:
                return self._search_pinecone(query_embedding, top_k)
            else:
                return self._search_chromadb(query_embedding, top_k)
        except Exception as e:
            st.error(f"Error searching documents: {str(e)}")
            return []
    
    def _search_pinecone(self, query_embedding: List[float], top_k: int) -> List[Dict]:
        """Search Pinecone"""
        results = self.index.query(
            vector=query_embedding,
            top_k=top_k,
            include_metadata=True
        )
        
        return [
            {
                'text': match['metadata']['text'],
                'score': match['score'],
                'metadata': match['metadata']
            }
            for match in results['matches']
        ]
    
    def _search_chromadb(self, query_embedding: List[float], top_k: int) -> List[Dict]:
        """Search ChromaDB"""
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k
        )
        
        documents = []
        for i in range(len(results['documents'][0])):
            documents.append({
                'text': results['documents'][0][i],
                'score': 1 - results['distances'][0][i],  # Convert distance to similarity
                'metadata': results['metadatas'][0][i]
            })
        
        return documents
    
    def get_stats(self) -> Dict:
        """Get vector store statistics"""
        try:
            if self.use_pinecone:
                stats = self.index.describe_index_stats()
                return {
                    'total_vectors': stats['total_vector_count'],
                    'dimension': stats['dimension']
                }
            else:
                count = self.collection.count()
                return {
                    'total_vectors': count,
                    'dimension': Config.EMBEDDING_DIMENSION
                }
        except Exception as e:
            return {'error': str(e)}