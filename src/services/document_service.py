"""
Document processing and management service.
"""

import os
import json
import time
from typing import List, Dict, Any, Optional, Tuple
import logging
from pathlib import Path

from langchain.document_loaders import PyPDFDirectoryLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document

from ..models.chat_models import DocumentChunk
from ..models.config_models import RAGConfig
from ..utils.file_utils import ensure_directory_exists, list_files_with_extension
from ..utils.text_processing import chunk_text_smart, preprocess_text
from ..utils.logging_utils import PerformanceLogger

logger = logging.getLogger(__name__)


class DocumentService:
    """Service for loading, processing, and managing documents."""
    
    def __init__(self, config: RAGConfig):
        """
        Initialize the document service.
        
        Args:
            config: RAG configuration
        """
        self.config = config
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        
    def load_documents_from_directory(self, directory_path: str) -> List[DocumentChunk]:
        """
        Load and process documents from a directory.
        
        Args:
            directory_path: Path to directory containing documents
            
        Returns:
            List of processed document chunks
        """
        if not os.path.exists(directory_path):
            logger.warning(f"Directory not found: {directory_path}")
            return []
        
        all_chunks = []
        
        with PerformanceLogger(logger, f"Loading documents from {directory_path}"):
            # Load PDF files
            pdf_chunks = self._load_pdf_documents(directory_path)
            all_chunks.extend(pdf_chunks)
            
            # Load text files
            text_chunks = self._load_text_documents(directory_path)
            all_chunks.extend(text_chunks)
            
            # Load structured Q&A files
            qa_chunks = self._load_qa_documents(directory_path)
            all_chunks.extend(qa_chunks)
        
        logger.info(f"Loaded {len(all_chunks)} document chunks from {directory_path}")
        return all_chunks
    
    def _load_pdf_documents(self, directory_path: str) -> List[DocumentChunk]:
        """Load and process PDF documents."""
        chunks = []
        
        try:
            pdf_files = list_files_with_extension(directory_path, "pdf")
            
            if not pdf_files:
                logger.info("No PDF files found")
                return chunks
            
            loader = PyPDFDirectoryLoader(directory_path)
            documents = loader.load()
            
            for doc in documents:
                doc_chunks = self._process_document(doc, "pdf")
                chunks.extend(doc_chunks)
                
        except Exception as e:
            logger.error(f"Failed to load PDF documents: {e}")
        
        return chunks
    
    def _load_text_documents(self, directory_path: str) -> List[DocumentChunk]:
        """Load and process text documents."""
        chunks = []
        
        try:
            text_files = list_files_with_extension(directory_path, "txt")
            
            for file_path in text_files:
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        content = f.read()
                    
                    # Create a document object
                    doc = Document(
                        page_content=content,
                        metadata={"source": file_path, "file_type": "txt"}
                    )
                    
                    doc_chunks = self._process_document(doc, "txt")
                    chunks.extend(doc_chunks)
                    
                except Exception as e:
                    logger.error(f"Failed to load text file {file_path}: {e}")
                    
        except Exception as e:
            logger.error(f"Failed to load text documents: {e}")
        
        return chunks
    
    def _load_qa_documents(self, directory_path: str) -> List[DocumentChunk]:
        """Load and process structured Q&A documents."""
        chunks = []
        
        # Look for source.txt file with Q&A pairs
        qa_file = os.path.join(directory_path, "source.txt")
        
        if not os.path.exists(qa_file):
            logger.info("No Q&A source file found")
            return chunks
        
        try:
            with open(qa_file, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # Parse Q&A pairs
            qa_pairs = self._parse_qa_content(content)
            
            for i, (question, answer) in enumerate(qa_pairs):
                chunk = DocumentChunk(
                    content=f"Question: {question}\nAnswer: {answer}",
                    source=qa_file,
                    chunk_id=f"qa_{i}",
                    metadata={
                        "type": "qa_pair",
                        "question": question,
                        "answer": answer,
                        "file_type": "qa"
                    }
                )
                chunks.append(chunk)
            
            logger.info(f"Loaded {len(qa_pairs)} Q&A pairs")
            
        except Exception as e:
            logger.error(f"Failed to load Q&A documents: {e}")
        
        return chunks
    
    def _parse_qa_content(self, content: str) -> List[Tuple[str, str]]:
        """
        Parse Q&A content from text file.
        
        Args:
            content: Raw content from Q&A file
            
        Returns:
            List of (question, answer) tuples
        """
        qa_pairs = []
        
        # Split by lines and look for Question/Answer patterns
        lines = content.strip().split('\n')
        current_question = None
        current_answer = None
        
        for line in lines:
            line = line.strip()
            
            if line.startswith("Question:"):
                # Save previous pair if exists
                if current_question and current_answer:
                    qa_pairs.append((current_question, current_answer))
                
                # Start new question
                current_question = line[9:].strip()  # Remove "Question: "
                current_answer = None
                
            elif line.startswith("Answer:"):
                current_answer = line[7:].strip()  # Remove "Answer: "
                
            elif current_answer and line:
                # Continue answer on next line
                current_answer += " " + line
        
        # Add last pair
        if current_question and current_answer:
            qa_pairs.append((current_question, current_answer))
        
        return qa_pairs
    
    def _process_document(self, document: Document, file_type: str) -> List[DocumentChunk]:
        """
        Process a single document into chunks.
        
        Args:
            document: Document to process
            file_type: Type of file (pdf, txt, etc.)
            
        Returns:
            List of document chunks
        """
        chunks = []
        
        try:
            # Preprocess content
            content = preprocess_text(document.page_content)
            
            if not content:
                return chunks
            
            # Use smart chunking
            text_chunks = chunk_text_smart(
                content,
                chunk_size=self.config.chunk_size,
                overlap=self.config.chunk_overlap
            )
            
            for chunk_data in text_chunks:
                chunk = DocumentChunk(
                    content=chunk_data['content'],
                    source=document.metadata.get('source', 'unknown'),
                    page_number=document.metadata.get('page', None),
                    chunk_id=f"{file_type}_{chunk_data['chunk_id']}",
                    metadata={
                        **document.metadata,
                        'file_type': file_type,
                        'chunk_start': chunk_data['start'],
                        'chunk_end': chunk_data['end'],
                        'chunk_length': chunk_data['length']
                    }
                )
                chunks.append(chunk)
                
        except Exception as e:
            logger.error(f"Failed to process document: {e}")
        
        return chunks
    
    def save_processed_documents(
        self,
        chunks: List[DocumentChunk],
        output_path: str
    ) -> bool:
        """
        Save processed document chunks to file.
        
        Args:
            chunks: List of document chunks to save
            output_path: Path to save the processed documents
            
        Returns:
            True if saved successfully
        """
        try:
            ensure_directory_exists(os.path.dirname(output_path))
            
            # Convert chunks to serializable format
            chunks_data = []
            for chunk in chunks:
                chunk_dict = {
                    'content': chunk.content,
                    'source': chunk.source,
                    'page_number': chunk.page_number,
                    'chunk_id': chunk.chunk_id,
                    'metadata': chunk.metadata,
                    'score': chunk.score
                }
                chunks_data.append(chunk_dict)
            
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump({
                    'chunks': chunks_data,
                    'total_chunks': len(chunks),
                    'processing_timestamp': time.time()
                }, f, indent=2, ensure_ascii=False)
            
            logger.info(f"Saved {len(chunks)} chunks to {output_path}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to save processed documents: {e}")
            return False
    
    def load_processed_documents(self, input_path: str) -> List[DocumentChunk]:
        """
        Load previously processed document chunks.
        
        Args:
            input_path: Path to load processed documents from
            
        Returns:
            List of document chunks
        """
        chunks = []
        
        try:
            if not os.path.exists(input_path):
                logger.warning(f"Processed documents file not found: {input_path}")
                return chunks
            
            with open(input_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            for chunk_data in data.get('chunks', []):
                chunk = DocumentChunk(
                    content=chunk_data['content'],
                    source=chunk_data['source'],
                    page_number=chunk_data.get('page_number'),
                    chunk_id=chunk_data.get('chunk_id'),
                    metadata=chunk_data.get('metadata'),
                    score=chunk_data.get('score')
                )
                chunks.append(chunk)
            
            logger.info(f"Loaded {len(chunks)} processed chunks from {input_path}")
            
        except Exception as e:
            logger.error(f"Failed to load processed documents: {e}")
        
        return chunks
    
    def get_document_statistics(self, chunks: List[DocumentChunk]) -> Dict[str, Any]:
        """
        Get statistics about the document collection.
        
        Args:
            chunks: List of document chunks
            
        Returns:
            Dictionary with statistics
        """
        if not chunks:
            return {"total_chunks": 0}
        
        # Count by file type
        file_types = {}
        sources = set()
        total_length = 0
        qa_pairs = 0
        
        for chunk in chunks:
            # File type stats
            file_type = chunk.metadata.get('file_type', 'unknown') if chunk.metadata else 'unknown'
            file_types[file_type] = file_types.get(file_type, 0) + 1
            
            # Source stats
            sources.add(chunk.source)
            
            # Content stats
            total_length += len(chunk.content)
            
            # Q&A pairs
            if chunk.metadata and chunk.metadata.get('type') == 'qa_pair':
                qa_pairs += 1
        
        return {
            "total_chunks": len(chunks),
            "unique_sources": len(sources),
            "file_types": file_types,
            "qa_pairs": qa_pairs,
            "total_content_length": total_length,
            "average_chunk_length": total_length / len(chunks) if chunks else 0
        }
