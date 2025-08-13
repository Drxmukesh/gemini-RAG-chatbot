import streamlit as st
from utils.vector_store import VectorStore
from utils.file_processor import FileProcessor
from utils.gemini_client import GeminiClient
from utils.chat_memory import ChatMemory
from config.settings import Config
import os

def render_sidebar():
    """Render the sidebar with file upload and settings"""
    
    with st.sidebar:
        st.title("🤖 AI Assistant")
        st.markdown("---")
        
        # File Upload Section
        st.subheader("📁 Upload Files")
        uploaded_files = st.file_uploader(
            "Choose files",
            accept_multiple_files=True,
            type=['txt', 'pdf', 'docx', 'jpg', 'jpeg', 'png', 'mp3', 'wav', 'mp4', 'avi'],
            help="Upload documents, images, audio, or video files"
        )
        
        # URL Input Section
        st.subheader("🌐 Add Web Content")
        url_input = st.text_input(
            "Enter URL",
            placeholder="https://example.com or YouTube URL",
            help="Add web pages or YouTube videos"
        )
        
        process_url_button = st.button("Process URL", disabled=not url_input)
        
        # Process uploaded files
        if uploaded_files:
            process_files_button = st.button("Process Files", type="primary")
            
            if process_files_button:
                process_uploaded_files(uploaded_files)
        
        # Process URL
        if process_url_button and url_input:
            process_url(url_input)
        
        st.markdown("---")
        
        # Vector Store Stats
        st.subheader("📊 Knowledge Base")
        display_vector_store_stats()
        
        st.markdown("---")
        
        # Chat Settings
        st.subheader("⚙️ Settings")
        
        # Vector store selection
        use_pinecone = st.checkbox(
            "Use Pinecone (requires API key)",
            value=False,
            help="Use Pinecone for vector storage, otherwise uses local ChromaDB"
        )
        
        # RAG settings
        top_k = st.slider(
            "Number of context documents",
            min_value=1,
            max_value=10,
            value=5,
            help="Number of relevant documents to retrieve for context"
        )
        
        # Store settings in session state
        st.session_state.use_pinecone = use_pinecone
        st.session_state.top_k = top_k
        
        st.markdown("---")
        
        # Chat History Management
        st.subheader("💬 Chat History")
        
        col1, col2 = st.columns(2)
        with col1:
            if st.button("Clear History"):
                chat_memory = ChatMemory()
                chat_memory.clear_history()
                st.rerun()
        
        with col2:
            if st.button("Export History"):
                chat_memory = ChatMemory()
                history_json = chat_memory.export_history()
                st.download_button(
                    "Download",
                    history_json,
                    file_name="chat_history.json",
                    mime="application/json"
                )

def process_uploaded_files(uploaded_files):
    """Process uploaded files and add to vector store"""
    if 'vector_store' not in st.session_state:
        st.session_state.vector_store = VectorStore(use_pinecone=st.session_state.get('use_pinecone', False))
    
    file_processor = FileProcessor()
    gemini_client = GeminiClient()
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    all_texts = []
    all_metadatas = []
    all_embeddings = []
    
    for i, uploaded_file in enumerate(uploaded_files):
        status_text.text(f"Processing {uploaded_file.name}...")
        progress_bar.progress((i + 1) / len(uploaded_files))
        
        # Process file
        texts, metadatas = file_processor.process_file(uploaded_file)
        
        if texts:
            # Generate embeddings
            for text, metadata in zip(texts, metadatas):
                embedding = gemini_client.generate_embeddings(text)
                if embedding:
                    all_texts.append(text)
                    all_metadatas.append(metadata)
                    all_embeddings.append(embedding)
    
    # Add to vector store
    if all_texts:
        st.session_state.vector_store.add_documents(all_texts, all_metadatas, all_embeddings)
        st.success(f"Successfully processed {len(uploaded_files)} files and added {len(all_texts)} chunks to knowledge base!")
    else:
        st.error("No content could be extracted from the uploaded files.")
    
    progress_bar.empty()
    status_text.empty()

def process_url(url):
    """Process URL and add to vector store"""
    if 'vector_store' not in st.session_state:
        st.session_state.vector_store = VectorStore(use_pinecone=st.session_state.get('use_pinecone', False))
    
    file_processor = FileProcessor()
    gemini_client = GeminiClient()
    
    with st.spinner(f"Processing URL: {url}"):
        # Process URL
        texts, metadatas = file_processor.process_url(url)
        
        if texts:
            # Generate embeddings
            all_embeddings = []
            for text in texts:
                embedding = gemini_client.generate_embeddings(text)
                if embedding:
                    all_embeddings.append(embedding)
            
            # Add to vector store
            if all_embeddings:
                st.session_state.vector_store.add_documents(texts, metadatas, all_embeddings)
                st.success(f"Successfully processed URL and added {len(texts)} chunks to knowledge base!")
            else:
                st.error("Could not generate embeddings for the URL content.")
        else:
            st.error("No content could be extracted from the URL.")

def display_vector_store_stats():
    """Display vector store statistics"""
    if 'vector_store' in st.session_state:
        stats = st.session_state.vector_store.get_stats()
        
        if 'error' in stats:
            st.error(f"Error getting stats: {stats['error']}")
        else:
            st.metric("Documents", stats.get('total_vectors', 0))
            st.metric("Dimensions", stats.get('dimension', 0))
    else:
        st.info("No knowledge base initialized yet")