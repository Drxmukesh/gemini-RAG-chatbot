import streamlit as st
import os
from config.settings import Config
from components.sidebar import render_sidebar
from components.chat_interface import render_chat_interface, render_example_queries

# Page configuration
st.set_page_config(
    page_title=Config.PAGE_TITLE,
    page_icon=Config.PAGE_ICON,
    layout="wide",
    initial_sidebar_state="expanded"
)

def main():
    """Main application function"""
    
    # Check for required API keys
    if not Config.GOOGLE_API_KEY:
        st.error("🔑 Please set your GOOGLE_API_KEY in the .env file to use this application.")
        st.info("1. Copy `.env.example` to `.env`\n2. Add your Gemini API key\n3. Restart the application")
        st.stop()
    
    # Custom CSS
    st.markdown("""
    <style>
    .main-header {
        text-align: center;
        padding: 1rem 0;
        margin-bottom: 2rem;
    }
    
    .feature-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        margin: 0.5rem 0;
    }
    
    .stButton > button {
        width: 100%;
        border-radius: 20px;
        border: none;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
    }
    
    .stButton > button:hover {
        background: linear-gradient(135deg, #764ba2 0%, #667eea 100%);
        transform: translateY(-2px);
        transition: all 0.3s ease;
    }
    </style>
    """, unsafe_allow_html=True)
    
    # Main header
    st.markdown("""
    <div class="main-header">
        <h1>🤖 AI Assistant with RAG</h1>
        <p>Upload files, add web content, and chat with your personalized AI assistant</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Render sidebar
    render_sidebar()
    
    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # Chat interface
        render_chat_interface()
    
    with col2:
        # Features and examples
        st.subheader("✨ Features")
        
        features = [
            "📄 Process PDFs, Word docs, text files",
            "🖼️ Analyze images with AI vision",
            "🎵 Transcribe audio and video files",
            "🌐 Extract content from web pages",
            "📺 Get YouTube video transcripts",
            "🧠 Smart context retrieval (RAG)",
            "💬 Persistent chat memory",
            "🔍 Semantic search across all content"
        ]
        
        for feature in features:
            st.markdown(f"""
            <div class="feature-card">
                {feature}
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        # Example queries
        render_example_queries()
        
        st.markdown("---")
        
        # Help section
        with st.expander("❓ How to use"):
            st.markdown("""
            **Getting Started:**
            1. Upload files using the sidebar
            2. Add web URLs or YouTube links
            3. Start chatting with your AI assistant
            
            **Supported File Types:**
            - **Documents:** PDF, Word (.docx)
            - **Images:** JPG, PNG, GIF, WebP
            - **Audio:** MP3, WAV, M4A
            - **Video:** MP4, AVI, MOV
            - **Text:** TXT, Markdown, Code files
            
            **Pro Tips:**
            - Upload multiple files for comprehensive knowledge base
            - Use specific questions for better results
            - Include images in your queries for multimodal analysis
            - Check the sources to verify information
            """)
        
        # API Key status
        with st.expander("🔧 Configuration"):
            st.write("**API Key Status:**")
            st.success("✅ Gemini API") if Config.GOOGLE_API_KEY else st.error("❌ Gemini API")
            
            if Config.PINECONE_API_KEY:
                st.success("✅ Pinecone API (Optional)")
            else:
                st.info("ℹ️ Using local ChromaDB (Pinecone not configured)")
            
            st.write("**Vector Store:**")
            store_type = "Pinecone" if st.session_state.get('use_pinecone', False) and Config.PINECONE_API_KEY else "ChromaDB (Local)"
            st.info(f"Using: {store_type}")

if __name__ == "__main__":
    main()