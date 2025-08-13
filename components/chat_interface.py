import streamlit as st
from utils.gemini_client import GeminiClient
from utils.vector_store import VectorStore
from utils.chat_memory import ChatMemory
from PIL import Image
import io

def render_chat_interface():
    """Render the main chat interface"""
    
    # Initialize components
    if 'gemini_client' not in st.session_state:
        st.session_state.gemini_client = GeminiClient()
    
    if 'chat_memory' not in st.session_state:
        st.session_state.chat_memory = ChatMemory()
    
    if 'vector_store' not in st.session_state:
        st.session_state.vector_store = VectorStore(use_pinecone=st.session_state.get('use_pinecone', False))
    
    # Display chat history
    display_chat_history()
    
    # Chat input section
    render_chat_input()

def display_chat_history():
    """Display the chat history"""
    chat_history = st.session_state.chat_memory.get_history()
    
    if not chat_history:
        st.info("👋 Welcome! Upload some files or ask me anything to get started.")
        return
    
    for message in chat_history:
        with st.chat_message(message['role']):
            st.write(message['content'])
            
            # Display metadata if available
            if message.get('metadata'):
                metadata = message['metadata']
                if metadata.get('sources'):
                    with st.expander("📚 Sources"):
                        for source in metadata['sources']:
                            st.write(f"• {source}")

def render_chat_input():
    """Render the chat input area"""
    
    # Image upload for multimodal queries
    col1, col2 = st.columns([3, 1])
    
    with col2:
        uploaded_image = st.file_uploader(
            "Upload image for analysis",
            type=['jpg', 'jpeg', 'png', 'gif', 'bmp', 'webp'],
            key="chat_image"
        )
    
    # Chat input
    if prompt := st.chat_input("Ask me anything..."):
        handle_user_input(prompt, uploaded_image)

def handle_user_input(prompt: str, uploaded_image=None):
    """Handle user input and generate response"""
    
    # Display user message
    with st.chat_message("user"):
        st.write(prompt)
        if uploaded_image:
            image = Image.open(uploaded_image)
            st.image(image, caption="Uploaded image", use_column_width=True)
    
    # Add user message to memory
    st.session_state.chat_memory.add_message("user", prompt)
    
    # Generate response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response, sources = generate_response(prompt, uploaded_image)
            st.write(response)
            
            # Display sources if available
            if sources:
                with st.expander("📚 Sources used"):
                    for i, source in enumerate(sources, 1):
                        st.write(f"{i}. **{source['metadata'].get('source', 'Unknown')}** (Score: {source['score']:.3f})")
                        st.write(f"   {source['text'][:200]}...")
    
    # Add assistant response to memory
    metadata = {'sources': [s['metadata'].get('source', 'Unknown') for s in sources]} if sources else {}
    st.session_state.chat_memory.add_message("assistant", response, metadata)

def generate_response(prompt: str, uploaded_image=None):
    """Generate response using RAG and Gemini"""
    
    # Get relevant context from vector store
    context_docs = []
    sources = []
    
    try:
        # Generate embedding for the query
        query_embedding = st.session_state.gemini_client.generate_embeddings(prompt)
        
        if query_embedding:
            # Search for relevant documents
            top_k = st.session_state.get('top_k', 5)
            search_results = st.session_state.vector_store.search(query_embedding, top_k)
            
            if search_results:
                context_docs = [doc['text'] for doc in search_results]
                sources = search_results
    
    except Exception as e:
        st.error(f"Error retrieving context: {str(e)}")
    
    # Prepare images for multimodal input
    images = []
    if uploaded_image:
        image = Image.open(uploaded_image)
        images.append(image)
    
    # Generate response
    try:
        response = st.session_state.gemini_client.generate_response(
            prompt=prompt,
            context=context_docs,
            images=images
        )
        return response, sources
    
    except Exception as e:
        error_response = f"I apologize, but I encountered an error: {str(e)}"
        return error_response, []

def render_example_queries():
    """Render example queries for users"""
    st.subheader("💡 Try these examples:")
    
    examples = [
        "Summarize the uploaded documents",
        "What are the key points from the video transcript?",
        "Analyze this image and tell me what you see",
        "Compare information from different sources",
        "What questions can I ask based on the uploaded content?"
    ]
    
    cols = st.columns(len(examples))
    for i, example in enumerate(examples):
        with cols[i]:
            if st.button(example, key=f"example_{i}"):
                st.session_state.example_query = example
                st.rerun()
    
    # Handle example query selection
    if hasattr(st.session_state, 'example_query'):
        handle_user_input(st.session_state.example_query)
        del st.session_state.example_query