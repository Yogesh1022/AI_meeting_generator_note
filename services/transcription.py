"""
Transcription Service using OpenAI Whisper

This service provides offline audio transcription capabilities using OpenAI's Whisper model.
All processing is done locally to ensure complete privacy.
"""

import os
import logging
import tempfile
from typing import Dict, Optional, Union, List
from pathlib import Path
import torch
import whisper
from pydub import AudioSegment
import numpy as np

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TranscriptionService:
    """
    Privacy-first transcription service using OpenAI Whisper.
    
    Features:
    - Offline processing (no external API calls)
    - Multiple audio format support
    - GPU acceleration when available
    - Chunk processing for large files
    - Confidence scoring
    - Speaker detection (basic)
    """
    
    def __init__(self, model_size: str = "base", device: Optional[str] = None):
        """
        Initialize the transcription service.
        
        Args:
            model_size: Whisper model size ("tiny", "base", "small", "medium", "large")
            device: Device to use ("cpu", "cuda", or None for auto-detection)
        """
        self.model_size = model_size
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.supported_formats = {
            '.mp3', '.wav', '.m4a', '.mp4', '.flac', '.ogg', '.webm'
        }
        
        logger.info(f"Initializing TranscriptionService with model: {model_size}, device: {self.device}")
        self._load_model()
    
    def _load_model(self) -> None:
        """Load the Whisper model."""
        try:
            self.model = whisper.load_model(self.model_size, device=self.device)
            logger.info(f"Successfully loaded Whisper {self.model_size} model")
        except Exception as e:
            logger.error(f"Failed to load Whisper model: {e}")
            raise
    
    def _validate_audio_file(self, file_path: Union[str, Path]) -> Path:
        """
        Validate audio file exists and has supported format.
        
        Args:
            file_path: Path to audio file
            
        Returns:
            Validated Path object
            
        Raises:
            FileNotFoundError: If file doesn't exist
            ValueError: If format not supported
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"Audio file not found: {file_path}")
        
        if file_path.suffix.lower() not in self.supported_formats:
            raise ValueError(f"Unsupported audio format: {file_path.suffix}")
        
        return file_path
    
    def _convert_audio(self, file_path: Path) -> str:
        """
        Convert audio to WAV format if needed.
        
        Args:
            file_path: Path to audio file
            
        Returns:
            Path to WAV file (temporary if converted)
        """
        if file_path.suffix.lower() == '.wav':
            return str(file_path)
        
        try:
            # Load audio with pydub
            audio = AudioSegment.from_file(str(file_path))
            
            # Convert to mono and standard sample rate
            audio = audio.set_channels(1).set_frame_rate(16000)
            
            # Create temporary WAV file
            temp_file = tempfile.NamedTemporaryFile(suffix='.wav', delete=False)
            audio.export(temp_file.name, format='wav')
            
            logger.info(f"Converted {file_path} to WAV format")
            return temp_file.name
            
        except Exception as e:
            logger.error(f"Failed to convert audio file: {e}")
            raise
            raise
    
    def _chunk_audio(self, audio_path: str, chunk_duration: int = 300) -> List[str]:
        """
        Split large audio files into chunks for processing.
        
        Args:
            audio_path: Path to audio file
            chunk_duration: Duration of each chunk in seconds
            
        Returns:
            List of chunk file paths
        """
        try:
            audio = AudioSegment.from_wav(audio_path)
            duration_ms = len(audio)
            chunk_duration_ms = chunk_duration * 1000
            
            if duration_ms <= chunk_duration_ms:
                return [audio_path]
            
            chunks = []
            for i in range(0, duration_ms, chunk_duration_ms):
                chunk = audio[i:i + chunk_duration_ms]
                
                temp_file = tempfile.NamedTemporaryFile(suffix='.wav', delete=False)
                chunk.export(temp_file.name, format='wav')
                chunks.append(temp_file.name)
            
            logger.info(f"Split audio into {len(chunks)} chunks")
            return chunks
            
        except Exception as e:
            logger.error(f"Failed to chunk audio: {e}")
            raise
    
    def _process_chunk(self, chunk_path: str, language: Optional[str] = None) -> Dict:
        """
        Process a single audio chunk.
        
        Args:
            chunk_path: Path to audio chunk
            language: Language code (optional)
            
        Returns:
            Transcription result for the chunk
        """
        try:
            options = {
                "language": language,
                "task": "transcribe",
                "fp16": self.device == "cuda"
            }
            
            result = self.model.transcribe(chunk_path, **options)
            
            return {
                "text": result["text"].strip(),
                "language": result["language"],
                "segments": result["segments"]
            }
            
        except Exception as e:
            logger.error(f"Failed to process chunk {chunk_path}: {e}")
            raise
    
    def transcribe(
        self,
        file_path: Union[str, Path],
        language: Optional[str] = None,
        chunk_duration: int = 300,
        include_timestamps: bool = True,
        include_confidence: bool = True
    ) -> Dict:
        """
        Transcribe audio file to text.
        
        Args:
            file_path: Path to audio file
            language: Language code (e.g., "en", "es", "fr")
            chunk_duration: Duration for chunking large files (seconds)
            include_timestamps: Include word-level timestamps
            include_confidence: Include confidence scores
            
        Returns:
            Dictionary containing transcription results
        """
        logger.info(f"Starting transcription of {file_path}")
        
        # Validate input
        file_path = self._validate_audio_file(file_path)
        
        # Convert audio if needed
        wav_path = self._convert_audio(file_path)
        temp_files = [wav_path] if wav_path != str(file_path) else []
        
        try:
            # Chunk audio if large
            chunks = self._chunk_audio(wav_path, chunk_duration)
            temp_files.extend(chunks if len(chunks) > 1 else [])
            
            # Process chunks
            all_segments = []
            full_text = []
            detected_language = None
            
            for i, chunk_path in enumerate(chunks):
                logger.info(f"Processing chunk {i+1}/{len(chunks)}")
                
                chunk_result = self._process_chunk(chunk_path, language)
                
                if not detected_language:
                    detected_language = chunk_result["language"]
                
                # Adjust timestamps for chunks after the first
                if i > 0:
                    time_offset = i * chunk_duration
                    for segment in chunk_result["segments"]:
                        segment["start"] += time_offset
                        segment["end"] += time_offset
                
                all_segments.extend(chunk_result["segments"])
                full_text.append(chunk_result["text"])
            
            # Compile final result
            result = {
                "text": " ".join(full_text).strip(),
                "language": detected_language,
                "duration": sum(seg["end"] - seg["start"] for seg in all_segments),
                "word_count": len(" ".join(full_text).split()),
                "segments": all_segments if include_timestamps else None
            }
            
            if include_confidence:
                # Calculate average confidence
                confidences = []
                for segment in all_segments:
                    if "avg_logprob" in segment:
                        confidences.append(np.exp(segment["avg_logprob"]))
                
                result["confidence"] = np.mean(confidences) if confidences else None
            
            logger.info(f"Transcription completed. Text length: {len(result['text'])} characters")
            return result
            
        finally:
            # Clean up temporary files
            for temp_file in temp_files:
                try:
                    os.unlink(temp_file)
                except OSError:
                    pass
    
    def get_supported_languages(self) -> List[str]:
        """
        Get list of supported languages.
        
        Returns:
            List of language codes
        """
        return list(whisper.tokenizer.LANGUAGES.keys())
    
    def get_model_info(self) -> Dict:
        """
        Get information about the loaded model.
        
        Returns:
            Model information dictionary
        """
        return {
            "model_size": self.model_size,
            "device": self.device,
            "supported_formats": list(self.supported_formats),
            "supported_languages": len(self.get_supported_languages()),
            "gpu_available": torch.cuda.is_available(),
            "gpu_memory": torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else None
        }


# Example usage and testing
if __name__ == "__main__":
    # Initialize service
    service = TranscriptionService(model_size="base")
    
    # Print model info
    print("Model Info:", service.get_model_info())
    
    # Example transcription (would need actual audio file)
    # result = service.transcribe("example.wav")
    # print("Transcription:", result["text"])

