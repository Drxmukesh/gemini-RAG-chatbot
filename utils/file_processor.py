import streamlit as st
from typing import List, Dict, Any, Optional, Tuple
import PyPDF2
import docx
from PIL import Image
import cv2
import whisper
import requests
from bs4 import BeautifulSoup
import trafilatura
import io
import base64
import tempfile
import os
from moviepy.editor import VideoFileClip
from youtube_transcript_api import YouTubeTranscriptApi
import re
from config.settings import Config

class FileProcessor:
    def __init__(self):
        self.whisper_model = None
    
    def process_file(self, uploaded_file) -> Tuple[List[str], List[Dict]]:
        """Process uploaded file and return text chunks with metadata"""
        file_extension = os.path.splitext(uploaded_file.name)[1].lower()
        
        try:
            if file_extension in Config.SUPPORTED_FILE_TYPES['text']:
                return self._process_text_file(uploaded_file)
            elif file_extension in Config.SUPPORTED_FILE_TYPES['document']:
                return self._process_document(uploaded_file)
            elif file_extension in Config.SUPPORTED_FILE_TYPES['image']:
                return self._process_image(uploaded_file)
            elif file_extension in Config.SUPPORTED_FILE_TYPES['audio']:
                return self._process_audio(uploaded_file)
            elif file_extension in Config.SUPPORTED_FILE_TYPES['video']:
                return self._process_video(uploaded_file)
            else:
                st.error(f"Unsupported file type: {file_extension}")
                return [], []
        
        except Exception as e:
            st.error(f"Error processing file {uploaded_file.name}: {str(e)}")
            return [], []
    
    def _process_text_file(self, uploaded_file) -> Tuple[List[str], List[Dict]]:
        """Process text files"""
        content = uploaded_file.read().decode('utf-8')
        chunks = self._split_text(content)
        
        metadatas = [{
            'source': uploaded_file.name,
            'type': 'text',
            'chunk_index': i
        } for i in range(len(chunks))]
        
        return chunks, metadatas
    
    def _process_document(self, uploaded_file) -> Tuple[List[str], List[Dict]]:
        """Process PDF and Word documents"""
        file_extension = os.path.splitext(uploaded_file.name)[1].lower()
        
        if file_extension == '.pdf':
            return self._process_pdf(uploaded_file)
        elif file_extension in ['.docx', '.doc']:
            return self._process_docx(uploaded_file)
    
    def _process_pdf(self, uploaded_file) -> Tuple[List[str], List[Dict]]:
        """Process PDF files"""
        pdf_reader = PyPDF2.PdfReader(uploaded_file)
        text_content = ""
        
        for page_num, page in enumerate(pdf_reader.pages):
            text_content += f"\n--- Page {page_num + 1} ---\n"
            text_content += page.extract_text()
        
        chunks = self._split_text(text_content)
        metadatas = [{
            'source': uploaded_file.name,
            'type': 'pdf',
            'chunk_index': i
        } for i in range(len(chunks))]
        
        return chunks, metadatas
    
    def _process_docx(self, uploaded_file) -> Tuple[List[str], List[Dict]]:
        """Process Word documents"""
        doc = docx.Document(uploaded_file)
        text_content = ""
        
        for paragraph in doc.paragraphs:
            text_content += paragraph.text + "\n"
        
        chunks = self._split_text(text_content)
        metadatas = [{
            'source': uploaded_file.name,
            'type': 'docx',
            'chunk_index': i
        } for i in range(len(chunks))]
        
        return chunks, metadatas
    
    def _process_image(self, uploaded_file) -> Tuple[List[str], List[Dict]]:
        """Process image files using Gemini Vision"""
        from utils.gemini_client import GeminiClient
        
        image = Image.open(uploaded_file)
        gemini_client = GeminiClient()
        
        # Generate detailed description
        description = gemini_client.analyze_image(
            image, 
            "Provide a detailed description of this image, including objects, text, colors, composition, and any other relevant details."
        )
        
        chunks = [description]
        metadatas = [{
            'source': uploaded_file.name,
            'type': 'image',
            'chunk_index': 0
        }]
        
        return chunks, metadatas
    
    def _process_audio(self, uploaded_file) -> Tuple[List[str], List[Dict]]:
        """Process audio files using Whisper"""
        if self.whisper_model is None:
            self.whisper_model = whisper.load_model("base")
        
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as tmp_file:
            tmp_file.write(uploaded_file.read())
            tmp_file_path = tmp_file.name
        
        try:
            # Transcribe audio
            result = self.whisper_model.transcribe(tmp_file_path)
            transcript = result["text"]
            
            chunks = self._split_text(transcript)
            metadatas = [{
                'source': uploaded_file.name,
                'type': 'audio',
                'chunk_index': i
            } for i in range(len(chunks))]
            
            return chunks, metadatas
        
        finally:
            # Clean up temporary file
            os.unlink(tmp_file_path)
    
    def _process_video(self, uploaded_file) -> Tuple[List[str], List[Dict]]:
        """Process video files by extracting audio and transcribing"""
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as tmp_file:
            tmp_file.write(uploaded_file.read())
            tmp_file_path = tmp_file.name
        
        try:
            # Extract audio from video
            video = VideoFileClip(tmp_file_path)
            audio_path = tmp_file_path.replace(os.path.splitext(tmp_file_path)[1], '.wav')
            video.audio.write_audiofile(audio_path, verbose=False, logger=None)
            
            # Transcribe audio
            if self.whisper_model is None:
                self.whisper_model = whisper.load_model("base")
            
            result = self.whisper_model.transcribe(audio_path)
            transcript = result["text"]
            
            chunks = self._split_text(transcript)
            metadatas = [{
                'source': uploaded_file.name,
                'type': 'video',
                'chunk_index': i
            } for i in range(len(chunks))]
            
            return chunks, metadatas
        
        finally:
            # Clean up temporary files
            os.unlink(tmp_file_path)
            if os.path.exists(audio_path):
                os.unlink(audio_path)
    
    def process_url(self, url: str) -> Tuple[List[str], List[Dict]]:
        """Process web URLs"""
        try:
            # Check if it's a YouTube URL
            if 'youtube.com' in url or 'youtu.be' in url:
                return self._process_youtube_url(url)
            else:
                return self._process_web_url(url)
        
        except Exception as e:
            st.error(f"Error processing URL {url}: {str(e)}")
            return [], []
    
    def _process_youtube_url(self, url: str) -> Tuple[List[str], List[Dict]]:
        """Process YouTube URLs by extracting transcript"""
        # Extract video ID from URL
        video_id_match = re.search(r'(?:v=|\/)([0-9A-Za-z_-]{11}).*', url)
        if not video_id_match:
            st.error("Could not extract video ID from YouTube URL")
            return [], []
        
        video_id = video_id_match.group(1)
        
        try:
            # Get transcript
            transcript_list = YouTubeTranscriptApi.get_transcript(video_id)
            transcript_text = " ".join([item['text'] for item in transcript_list])
            
            chunks = self._split_text(transcript_text)
            metadatas = [{
                'source': url,
                'type': 'youtube',
                'chunk_index': i
            } for i in range(len(chunks))]
            
            return chunks, metadatas
        
        except Exception as e:
            st.error(f"Could not get YouTube transcript: {str(e)}")
            return [], []
    
    def _process_web_url(self, url: str) -> Tuple[List[str], List[Dict]]:
        """Process regular web URLs"""
        try:
            # Use trafilatura for better content extraction
            downloaded = trafilatura.fetch_url(url)
            if downloaded:
                text_content = trafilatura.extract(downloaded)
                if text_content:
                    chunks = self._split_text(text_content)
                    metadatas = [{
                        'source': url,
                        'type': 'web',
                        'chunk_index': i
                    } for i in range(len(chunks))]
                    
                    return chunks, metadatas
            
            # Fallback to requests + BeautifulSoup
            response = requests.get(url, timeout=10)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Remove script and style elements
            for script in soup(["script", "style"]):
                script.decompose()
            
            text_content = soup.get_text()
            
            # Clean up text
            lines = (line.strip() for line in text_content.splitlines())
            chunks_raw = (phrase.strip() for line in lines for phrase in line.split("  "))
            text_content = ' '.join(chunk for chunk in chunks_raw if chunk)
            
            chunks = self._split_text(text_content)
            metadatas = [{
                'source': url,
                'type': 'web',
                'chunk_index': i
            } for i in range(len(chunks))]
            
            return chunks, metadatas
        
        except Exception as e:
            st.error(f"Error processing web URL: {str(e)}")
            return [], []
    
    def _split_text(self, text: str) -> List[str]:
        """Split text into chunks"""
        if not text.strip():
            return []
        
        # Simple text splitting - you can enhance this with more sophisticated methods
        words = text.split()
        chunks = []
        current_chunk = []
        current_length = 0
        
        for word in words:
            if current_length + len(word) + 1 > Config.CHUNK_SIZE:
                if current_chunk:
                    chunks.append(' '.join(current_chunk))
                    # Add overlap
                    overlap_words = current_chunk[-Config.CHUNK_OVERLAP//10:] if len(current_chunk) > Config.CHUNK_OVERLAP//10 else current_chunk
                    current_chunk = overlap_words + [word]
                    current_length = sum(len(w) for w in current_chunk) + len(current_chunk) - 1
                else:
                    current_chunk = [word]
                    current_length = len(word)
            else:
                current_chunk.append(word)
                current_length += len(word) + 1
        
        if current_chunk:
            chunks.append(' '.join(current_chunk))
        
        return chunks