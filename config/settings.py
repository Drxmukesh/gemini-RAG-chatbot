import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    # API Keys
    GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
    PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
    PINECONE_ENVIRONMENT = os.getenv("PINECONE_ENVIRONMENT")
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    
    # Vector Database Settings
    PINECONE_INDEX_NAME = "rag-chatbot"
    EMBEDDING_DIMENSION = 384
    
    # File Processing Settings
    MAX_FILE_SIZE = 100 * 1024 * 1024  # 100MB
    CHUNK_SIZE = 1000
    CHUNK_OVERLAP = 200
    
    # Streamlit Settings
    PAGE_TITLE = "AI Assistant with RAG"
    PAGE_ICON = "🤖"
    
    # Supported File Types
    SUPPORTED_FILE_TYPES = {
        'text': ['.txt', '.md', '.py', '.js', '.html', '.css', '.json'],
        'document': ['.pdf', '.docx', '.doc'],
        'image': ['.jpg', '.jpeg', '.png', '.gif', '.bmp', '.webp'],
        'audio': ['.mp3', '.wav', '.m4a', '.ogg'],
        'video': ['.mp4', '.avi', '.mov', '.mkv', '.webm']
    }