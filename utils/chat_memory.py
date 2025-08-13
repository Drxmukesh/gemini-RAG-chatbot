import streamlit as st
from typing import List, Dict, Any
import json
import os
from datetime import datetime

class ChatMemory:
    def __init__(self, session_id: str = None):
        self.session_id = session_id or "default"
        self.memory_file = f"chat_history_{self.session_id}.json"
        self.max_history = 50  # Maximum number of messages to keep
    
    def add_message(self, role: str, content: str, metadata: Dict = None):
        """Add a message to chat history"""
        if 'chat_history' not in st.session_state:
            st.session_state.chat_history = []
        
        message = {
            'role': role,
            'content': content,
            'timestamp': datetime.now().isoformat(),
            'metadata': metadata or {}
        }
        
        st.session_state.chat_history.append(message)
        
        # Keep only the last max_history messages
        if len(st.session_state.chat_history) > self.max_history:
            st.session_state.chat_history = st.session_state.chat_history[-self.max_history:]
        
        # Save to file
        self.save_to_file()
    
    def get_history(self) -> List[Dict]:
        """Get chat history"""
        if 'chat_history' not in st.session_state:
            st.session_state.chat_history = self.load_from_file()
        
        return st.session_state.chat_history
    
    def clear_history(self):
        """Clear chat history"""
        st.session_state.chat_history = []
        if os.path.exists(self.memory_file):
            os.remove(self.memory_file)
    
    def save_to_file(self):
        """Save chat history to file"""
        try:
            with open(self.memory_file, 'w') as f:
                json.dump(st.session_state.chat_history, f, indent=2)
        except Exception as e:
            st.error(f"Error saving chat history: {str(e)}")
    
    def load_from_file(self) -> List[Dict]:
        """Load chat history from file"""
        try:
            if os.path.exists(self.memory_file):
                with open(self.memory_file, 'r') as f:
                    return json.load(f)
        except Exception as e:
            st.error(f"Error loading chat history: {str(e)}")
        
        return []
    
    def get_context_for_rag(self, max_messages: int = 5) -> str:
        """Get recent chat history as context for RAG"""
        history = self.get_history()
        recent_messages = history[-max_messages:] if len(history) > max_messages else history
        
        context_parts = []
        for msg in recent_messages:
            role = "Human" if msg['role'] == 'user' else "Assistant"
            context_parts.append(f"{role}: {msg['content']}")
        
        return "\n".join(context_parts)
    
    def export_history(self) -> str:
        """Export chat history as JSON string"""
        history = self.get_history()
        return json.dumps(history, indent=2)
    
    def import_history(self, history_json: str):
        """Import chat history from JSON string"""
        try:
            imported_history = json.loads(history_json)
            st.session_state.chat_history = imported_history
            self.save_to_file()
            return True
        except Exception as e:
            st.error(f"Error importing chat history: {str(e)}")
            return False