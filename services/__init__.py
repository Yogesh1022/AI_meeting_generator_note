"""
MeetingMind AI Services Package

This package contains all the AI-powered services for meeting intelligence:
- Transcription: OpenAI Whisper for audio-to-text conversion
- Summarization: HuggingFace T5 model for meeting summaries
- Action Extraction: SpaCy + rule-based patterns for action items

All services run completely offline for maximum privacy.
"""

from .transcription import TranscriptionService
from .summarization import SummarizationService
from .action_extraction import ActionExtractionService

__all__ = [
    "TranscriptionService",
    "SummarizationService", 
    "ActionExtractionService"
]

__version__ = "1.0.0"

