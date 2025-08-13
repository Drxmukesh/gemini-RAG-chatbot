import google.generativeai as genai
from config.settings import Config
import streamlit as st
from typing import List, Dict, Any, Optional
import base64
import io
from PIL import Image

class GeminiClient:
    def __init__(self):
        if not Config.GOOGLE_API_KEY:
            st.error("Please set your GOOGLE_API_KEY in the .env file")
            st.stop()
        
        genai.configure(api_key=Config.GOOGLE_API_KEY)
        self.model = genai.GenerativeModel('gemini-1.5-pro')
        self.vision_model = genai.GenerativeModel('gemini-1.5-pro-vision')
    
    def generate_response(self, prompt: str, context: List[str] = None, images: List[Any] = None) -> str:
        """Generate response using Gemini API with optional context and images"""
        try:
            # Prepare the full prompt with context
            full_prompt = self._prepare_prompt(prompt, context)
            
            if images:
                # Use vision model for multimodal input
                response = self.vision_model.generate_content([full_prompt] + images)
            else:
                # Use text model
                response = self.model.generate_content(full_prompt)
            
            return response.text
        
        except Exception as e:
            st.error(f"Error generating response: {str(e)}")
            return "I apologize, but I encountered an error while processing your request."
    
    def _prepare_prompt(self, user_prompt: str, context: List[str] = None) -> str:
        """Prepare the full prompt with RAG context"""
        if not context:
            return user_prompt
        
        context_text = "\n\n".join([f"Context {i+1}: {ctx}" for i, ctx in enumerate(context)])
        
        full_prompt = f"""You are a helpful AI assistant. Use the following context to answer the user's question. 
If the context doesn't contain relevant information, you can use your general knowledge but mention that you're doing so.

Context Information:
{context_text}

User Question: {user_prompt}

Please provide a comprehensive and helpful response based on the context and your knowledge."""
        
        return full_prompt
    
    def analyze_image(self, image: Image.Image, prompt: str = "Describe this image in detail") -> str:
        """Analyze an image using Gemini Vision"""
        try:
            response = self.vision_model.generate_content([prompt, image])
            return response.text
        except Exception as e:
            st.error(f"Error analyzing image: {str(e)}")
            return "Unable to analyze the image."
    
    def generate_embeddings(self, text: str) -> List[float]:
        """Generate embeddings for text (using Gemini's embedding model)"""
        try:
            # Note: This is a placeholder - Gemini doesn't have a direct embedding API
            # You might want to use sentence-transformers or OpenAI embeddings instead
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer('all-MiniLM-L6-v2')
            embeddings = model.encode([text])
            return embeddings[0].tolist()
        except Exception as e:
            st.error(f"Error generating embeddings: {str(e)}")
            return []