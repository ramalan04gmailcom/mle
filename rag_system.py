"""
Mini-RAG System Implementation
A minimal Retrieval-Augmented Generation system for the GenAI technical assessment.
"""

import os
import json
import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import tiktoken
from sentence_transformers import SentenceTransformer
import faiss
from openai import OpenAI, AzureOpenAI
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

class MiniRAG:
    def __init__(self, openai_api_key: str = None, embedding_model: str = "all-MiniLM-L6-v2", 
                 azure_endpoint: str = None, azure_api_version: str = None, 
                 azure_deployment_name: str = None):
        """Initialize the Mini-RAG system."""
        # Configure OpenAI client for Azure or standard OpenAI
        if azure_endpoint:
            # Azure OpenAI configuration using AzureOpenAI client
            self.client = AzureOpenAI(
                api_key=openai_api_key,
                azure_endpoint=azure_endpoint,
                api_version=azure_api_version or "2024-12-01-preview"
            )
            self.deployment_name = azure_deployment_name
            self.is_azure = True
        else:
            # Standard OpenAI configuration
            self.client = OpenAI(api_key=openai_api_key)
            self.deployment_name = "gpt-3.5-turbo"
            self.is_azure = False
        
        self.embedding_model = SentenceTransformer(embedding_model)
        self.tokenizer = tiktoken.get_encoding("cl100k_base")
        self.index = None
        self.chunks = []
        self.chunk_metadata = []
        
    def chunk_text(self, text: str, chunk_size: int = 400, overlap: int = 50) -> List[str]:
        """Split text into overlapping chunks."""
        tokens = self.tokenizer.encode(text)
        chunks = []
        
        for i in range(0, len(tokens), chunk_size - overlap):
            chunk_tokens = tokens[i:i + chunk_size]
            chunk_text = self.tokenizer.decode(chunk_tokens)
            chunks.append(chunk_text)
            
        return chunks
    
    def load_documents(self, data_dir: str) -> None:
        """Load and process documents from directory."""
        data_path = Path(data_dir)
        all_chunks = []
        all_metadata = []
        
        for file_path in data_path.glob("*.md"):
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # Extract title from markdown
            title = file_path.stem.replace('_', ' ').title()
            
            # Chunk the document
            chunks = self.chunk_text(content)
            
            for i, chunk in enumerate(chunks):
                all_chunks.append(chunk)
                all_metadata.append({
                    'doc_id': f"doc_{file_path.stem}",
                    'chunk_id': i,
                    'title': title,
                    'file': file_path.name
                })
        
        self.chunks = all_chunks
        self.chunk_metadata = all_metadata
        
        # Create embeddings and FAISS index
        embeddings = self.embedding_model.encode(all_chunks)
        self.index = faiss.IndexFlatIP(embeddings.shape[1])
        self.index.add(embeddings.astype('float32'))
        
    def retrieve(self, query: str, top_k: int = 3, threshold: float = 0.6) -> List[Dict]:
        """Retrieve relevant chunks for a query."""
        query_embedding = self.embedding_model.encode([query])
        similarities, indices = self.index.search(query_embedding.astype('float32'), top_k)
        
        results = []
        for i, (similarity, idx) in enumerate(zip(similarities[0], indices[0])):
            if similarity >= threshold:
                results.append({
                    'chunk': self.chunks[idx],
                    'similarity': float(similarity),
                    'metadata': self.chunk_metadata[idx]
                })
        
        return results
    
    def generate_response(self, query: str, retrieved_chunks: List[Dict]) -> str:
        """Generate response using retrieved chunks."""
        if not retrieved_chunks:
            return "I cannot answer this question based on the available information."
        
        # Format context with citations
        context_parts = []
        for i, chunk_data in enumerate(retrieved_chunks):
            doc_id = chunk_data['metadata']['doc_id']
            context_parts.append(f"[{doc_id}] {chunk_data['chunk']}")
        
        context = "\n\n".join(context_parts)
        
        # Create the prompt
        system_prompt = """You are a helpful AI assistant with access to a knowledge base. Your responses must follow these rules:
1. Only use information from the provided context to answer questions
2. Always cite your sources using [doc_id] format
3. If the context doesn't contain relevant information, respond with "I cannot answer this question based on the available information"
4. Be concise and factual
5. If multiple sources provide conflicting information, acknowledge the conflict"""
        
        user_prompt = f"""Context:
{context}

Question: {query}

Please provide a response based on the context above. Remember to cite sources and abstain if the evidence is insufficient."""
        
        # Use the same API for both Azure and standard OpenAI
        response = self.client.chat.completions.create(
            model=self.deployment_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.7,
            max_tokens=500
        )
        return response.choices[0].message.content
    
    def query(self, question: str) -> Dict:
        """Process a query end-to-end."""
        retrieved_chunks = self.retrieve(question)
        response = self.generate_response(question, retrieved_chunks)
        
        return {
            'question': question,
            'retrieved_chunks': retrieved_chunks,
            'response': response,
            'abstained': len(retrieved_chunks) == 0
        }

