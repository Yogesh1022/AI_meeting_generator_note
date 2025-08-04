"""
Summarization Service using HuggingFace Transformers

This service provides offline text summarization capabilities using T5 model.
Specialized for meeting transcripts with multiple summary types.
"""

import logging
import re
from typing import Dict, List, Optional, Union
from dataclasses import dataclass
import torch
from transformers import (
    T5ForConditionalGeneration, 
    T5Tokenizer, 
    pipeline,
    AutoTokenizer,
    AutoModelForSeq2SeqLM
)
import numpy as np

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class SummaryConfig:
    """Configuration for different summary types."""
    max_length: int
    min_length: int
    temperature: float
    top_p: float
    repetition_penalty: float
    length_penalty: float


class SummarizationService:
    """
    Privacy-first summarization service using HuggingFace Transformers.
    
    Features:
    - Offline processing (no external API calls)
    - Multiple summary types (brief, detailed, bullet points)
    - Meeting-specific optimizations
    - GPU acceleration when available
    - Chunk processing for long texts
    - Key topics extraction
    """
    
    def __init__(self, model_name: str = "t5-small", device: Optional[str] = None):
        """
        Initialize the summarization service.
        
        Args:
            model_name: HuggingFace model name
            device: Device to use ("cpu", "cuda", or None for auto-detection)
        """
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.tokenizer = None
        self.pipeline = None
        
        # Summary configurations
        self.configs = {
            "brief": SummaryConfig(
                max_length=150, min_length=50, temperature=0.7,
                top_p=0.9, repetition_penalty=1.2, length_penalty=1.0
            ),
            "detailed": SummaryConfig(
                max_length=500, min_length=200, temperature=0.8,
                top_p=0.95, repetition_penalty=1.1, length_penalty=1.2
            ),
            "bullet_points": SummaryConfig(
                max_length=300, min_length=100, temperature=0.6,
                top_p=0.85, repetition_penalty=1.3, length_penalty=0.8
            )
        }
        
        logger.info(f"Initializing SummarizationService with model: {model_name}, device: {self.device}")
        self._load_model()
    
    def _load_model(self) -> None:
        """Load the T5 model and tokenizer."""
        try:
            self.tokenizer = T5Tokenizer.from_pretrained(self.model_name)
            self.model = T5ForConditionalGeneration.from_pretrained(self.model_name)
            
            # Move model to device
            self.model.to(self.device)
            
            # Create pipeline for easier use
            self.pipeline = pipeline(
                "summarization",
                model=self.model,
                tokenizer=self.tokenizer,
                device=0 if self.device == "cuda" else -1
            )
            
            logger.info(f"Successfully loaded {self.model_name} model")
            
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
    
    def _preprocess_text(self, text: str) -> str:
        """
        Preprocess text for better summarization.
        
        Args:
            text: Raw text to preprocess
            
        Returns:
            Cleaned and formatted text
        """
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove filler words common in meetings
        filler_words = [
            r'\b(um|uh|er|ah|like|you know|sort of|kind of)\b',
            r'\b(basically|actually|literally|obviously)\b'
        ]
        
        for pattern in filler_words:
            text = re.sub(pattern, '', text, flags=re.IGNORECASE)
        
        # Clean up punctuation
        text = re.sub(r'[.]{2,}', '.', text)
        text = re.sub(r'[,]{2,}', ',', text)
        
        # Ensure proper sentence endings
        text = re.sub(r'([.!?])\s*([A-Z])', r'\1 \2', text)
        
        return text.strip()
    
    def _chunk_text(self, text: str, max_chunk_length: int = 1000) -> List[str]:
        """
        Split long text into chunks for processing.
        
        Args:
            text: Text to chunk
            max_chunk_length: Maximum tokens per chunk
            
        Returns:
            List of text chunks
        """
        # Tokenize to check length
        tokens = self.tokenizer.encode(text, return_tensors="pt")
        
        if tokens.shape[1] <= max_chunk_length:
            return [text]
        
        # Split by sentences
        sentences = re.split(r'[.!?]+', text)
        chunks = []
        current_chunk = []
        current_length = 0
        
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
                
            sentence_tokens = len(self.tokenizer.encode(sentence))
            
            if current_length + sentence_tokens > max_chunk_length and current_chunk:
                chunks.append('. '.join(current_chunk) + '.')
                current_chunk = [sentence]
                current_length = sentence_tokens
            else:
                current_chunk.append(sentence)
                current_length += sentence_tokens
        
        if current_chunk:
            chunks.append('. '.join(current_chunk) + '.')
        
        logger.info(f"Split text into {len(chunks)} chunks")
        return chunks
    
    def _generate_summary(
        self, 
        text: str, 
        config: SummaryConfig,
        prefix: str = "summarize: "
    ) -> str:
        """
        Generate summary using T5 model.
        
        Args:
            text: Text to summarize
            config: Summary configuration
            prefix: Task prefix for T5
            
        Returns:
            Generated summary
        """
        try:
            # Prepare input
            input_text = prefix + text
            
            # Generate summary
            result = self.pipeline(
                input_text,
                max_length=config.max_length,
                min_length=config.min_length,
                temperature=config.temperature,
                top_p=config.top_p,
                repetition_penalty=config.repetition_penalty,
                length_penalty=config.length_penalty,
                do_sample=True,
                early_stopping=True
            )
            
            return result[0]["summary_text"].strip()
            
        except Exception as e:
            logger.error(f"Failed to generate summary: {e}")
            raise
    
    def _extract_key_topics(self, text: str, num_topics: int = 5) -> List[str]:
        """
        Extract key topics from text using simple keyword extraction.
        
        Args:
            text: Text to analyze
            num_topics: Number of topics to extract
            
        Returns:
            List of key topics
        """
        # Simple keyword extraction based on frequency and importance
        words = re.findall(r'\b[a-zA-Z]{4,}\b', text.lower())
        
        # Common stop words to exclude
        stop_words = {
            'that', 'this', 'with', 'have', 'will', 'from', 'they', 'been',
            'were', 'said', 'each', 'which', 'their', 'time', 'would', 'there',
            'could', 'other', 'more', 'very', 'what', 'know', 'just', 'first',
            'into', 'over', 'think', 'also', 'your', 'work', 'life', 'only',
            'new', 'years', 'way', 'may', 'say', 'come', 'its', 'now', 'find',
            'any', 'these', 'give', 'day', 'most', 'us'
        }
        
        # Filter and count words
        word_freq = {}
        for word in words:
            if word not in stop_words and len(word) > 3:
                word_freq[word] = word_freq.get(word, 0) + 1
        
        # Sort by frequency and return top topics
        sorted_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)
        return [word.title() for word, _ in sorted_words[:num_topics]]
    
    def summarize(
        self,
        text: str,
        summary_type: str = "detailed",
        include_topics: bool = True,
        max_chunk_length: int = 1000
    ) -> Dict:
        """
        Generate summary of the input text.
        
        Args:
            text: Text to summarize
            summary_type: Type of summary ("brief", "detailed", "bullet_points")
            include_topics: Whether to extract key topics
            max_chunk_length: Maximum tokens per chunk
            
        Returns:
            Dictionary containing summary and metadata
        """
        logger.info(f"Starting {summary_type} summarization")
        
        if summary_type not in self.configs:
            raise ValueError(f"Unknown summary type: {summary_type}")
        
        # Preprocess text
        processed_text = self._preprocess_text(text)
        
        if not processed_text.strip():
            return {
                "summary": "No meaningful content to summarize.",
                "summary_type": summary_type,
                "original_length": len(text),
                "summary_length": 0,
                "compression_ratio": 0,
                "key_topics": []
            }
        
        config = self.configs[summary_type]
        
        # Handle long texts by chunking
        chunks = self._chunk_text(processed_text, max_chunk_length)
        
        if len(chunks) == 1:
            # Single chunk processing
            if summary_type == "bullet_points":
                summary = self._generate_summary(
                    chunks[0], config, "summarize in bullet points: "
                )
            else:
                summary = self._generate_summary(chunks[0], config)
        else:
            # Multi-chunk processing
            chunk_summaries = []
            for i, chunk in enumerate(chunks):
                logger.info(f"Processing chunk {i+1}/{len(chunks)}")
                
                if summary_type == "bullet_points":
                    chunk_summary = self._generate_summary(
                        chunk, config, "summarize in bullet points: "
                    )
                else:
                    chunk_summary = self._generate_summary(chunk, config)
                
                chunk_summaries.append(chunk_summary)
            
            # Combine chunk summaries
            combined_text = " ".join(chunk_summaries)
            
            # Generate final summary from combined chunks
            if summary_type == "bullet_points":
                summary = self._generate_summary(
                    combined_text, config, "summarize in bullet points: "
                )
            else:
                summary = self._generate_summary(combined_text, config)
        
        # Extract key topics if requested
        topics = self._extract_key_topics(processed_text) if include_topics else []
        
        # Calculate metrics
        original_length = len(text)
        summary_length = len(summary)
        compression_ratio = summary_length / original_length if original_length > 0 else 0
        
        result = {
            "summary": summary,
            "summary_type": summary_type,
            "original_length": original_length,
            "summary_length": summary_length,
            "compression_ratio": compression_ratio,
            "key_topics": topics,
            "chunks_processed": len(chunks)
        }
        
        logger.info(f"Summarization completed. Compression ratio: {compression_ratio:.2f}")
        return result
    
    def generate_meeting_summary(self, transcript: str) -> Dict:
        """
        Generate a comprehensive meeting summary with multiple formats.
        
        Args:
            transcript: Meeting transcript text
            
        Returns:
            Dictionary with multiple summary formats
        """
        logger.info("Generating comprehensive meeting summary")
        
        # Generate different types of summaries
        brief = self.summarize(transcript, "brief", include_topics=False)
        detailed = self.summarize(transcript, "detailed", include_topics=True)
        bullet_points = self.summarize(transcript, "bullet_points", include_topics=False)
        
        return {
            "brief_summary": brief["summary"],
            "detailed_summary": detailed["summary"],
            "bullet_points": bullet_points["summary"],
            "key_topics": detailed["key_topics"],
            "metrics": {
                "original_length": detailed["original_length"],
                "brief_compression": brief["compression_ratio"],
                "detailed_compression": detailed["compression_ratio"],
                "bullet_compression": bullet_points["compression_ratio"]
            }
        }
    
    def get_model_info(self) -> Dict:
        """
        Get information about the loaded model.
        
        Returns:
            Model information dictionary
        """
        return {
            "model_name": self.model_name,
            "device": self.device,
            "summary_types": list(self.configs.keys()),
            "gpu_available": torch.cuda.is_available(),
            "model_parameters": sum(p.numel() for p in self.model.parameters()),
            "vocab_size": len(self.tokenizer)
        }


# Example usage and testing
if __name__ == "__main__":
    # Initialize service
    service = SummarizationService()
    
    # Print model info
    print("Model Info:", service.get_model_info())
    
    # Example summarization
    sample_text = """
    Today's meeting covered several important topics. We discussed the quarterly sales results,
    which showed a 15% increase compared to last quarter. The marketing team presented their
    new campaign strategy for the upcoming product launch. We also reviewed the budget
    allocations for the next fiscal year and decided to increase the R&D budget by 20%.
    Action items include finalizing the marketing materials by next Friday and scheduling
    follow-up meetings with key stakeholders.
    """
    
    result = service.summarize(sample_text, "detailed")
    print("Summary:", result["summary"])
    print("Key Topics:", result["key_topics"])

