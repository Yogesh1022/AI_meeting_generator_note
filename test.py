"""
MeetingMind Backend Test Suite

Comprehensive test suite for all MeetingMind backend components.
Tests services, API endpoints, and integration scenarios.
"""

import os
import sys
import json
import tempfile
import asyncio
from pathlib import Path
from typing import Dict, Any
import pytest
import pytest_asyncio
from fastapi.testclient import TestClient
from httpx import AsyncClient
import numpy as np

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from services import TranscriptionService, SummarizationService, ActionExtractionService
from main import app


class TestConfig:
    """Test configuration and fixtures."""
    
    # Sample test data
    SAMPLE_TEXT = """
    Today's meeting covered several important topics. John will prepare the quarterly report
    by Friday. We decided to increase the marketing budget by 20%. Sarah is responsible for
    coordinating with the design team. The deadline for the project proposal is next Tuesday.
    Action item: Schedule follow-up meeting with stakeholders. We agreed to implement the new
    customer feedback system. Mike should review the technical specifications before the
    next meeting. The team will focus on improving customer satisfaction metrics.
    """
    
    SAMPLE_MEETING_TRANSCRIPT = """
    Good morning everyone. Let's start today's quarterly review meeting. 
    
    First, let's discuss our Q3 results. Revenue increased by 15% compared to last quarter,
    which exceeded our target of 12%. The marketing team did an excellent job with the new
    campaign. Sarah, can you give us more details?
    
    Thank you, John. The social media campaign generated 40% more leads than expected.
    We should continue this strategy for Q4. I recommend increasing the social media budget
    by $50,000.
    
    That sounds reasonable. Mike, what about the technical side? Any issues with the platform?
    
    The platform is stable, but we need to upgrade our servers to handle the increased traffic.
    I'll prepare a proposal for new infrastructure by next Friday. We should also implement
    the new security features that were discussed last month.
    
    Perfect. Let's make sure we have everything ready for the board presentation next week.
    Action items: Sarah will finalize the marketing budget proposal, Mike will prepare the
    infrastructure upgrade plan, and I'll coordinate with the board for the presentation.
    
    Any other business? No? Great, meeting adjourned. Thank you everyone.
    """


class TestTranscriptionService:
    """Test cases for TranscriptionService."""
    
    @pytest.fixture(scope="class")
    def service(self):
        """Create transcription service instance."""
        return TranscriptionService(model_size="tiny")  # Use tiny model for faster tests
    
    def test_service_initialization(self, service):
        """Test service initialization."""
        assert service is not None
        assert service.model is not None
        assert service.model_size == "tiny"
        assert service.device in ["cpu", "cuda"]
    
    def test_get_model_info(self, service):
        """Test model info retrieval."""
        info = service.get_model_info()
        
        assert isinstance(info, dict)
        assert "model_size" in info
        assert "device" in info
        assert "supported_formats" in info
        assert "supported_languages" in info
        assert info["model_size"] == "tiny"
    
    def test_get_supported_languages(self, service):
        """Test supported languages retrieval."""
        languages = service.get_supported_languages()
        
        assert isinstance(languages, list)
        assert len(languages) > 0
        assert "en" in languages
    
    def test_validate_audio_file(self, service):
        """Test audio file validation."""
        # Test with non-existent file
        with pytest.raises(FileNotFoundError):
            service._validate_audio_file("nonexistent.wav")
        
        # Test with unsupported format
        with tempfile.NamedTemporaryFile(suffix=".txt") as temp_file:
            with pytest.raises(ValueError):
                service._validate_audio_file(temp_file.name)
    
    def test_create_test_audio(self):
        """Create a simple test audio file for testing."""
        # Create a simple sine wave audio file
        import wave
        import struct
        
        sample_rate = 16000
        duration = 2  # seconds
        frequency = 440  # Hz
        
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
            with wave.open(temp_file.name, 'w') as wav_file:
                wav_file.setnchannels(1)  # mono
                wav_file.setsampwidth(2)  # 16-bit
                wav_file.setframerate(sample_rate)
                
                for i in range(sample_rate * duration):
                    value = int(32767 * np.sin(2 * np.pi * frequency * i / sample_rate))
                    wav_file.writeframes(struct.pack('<h', value))
            
            return temp_file.name
    
    def test_transcription_with_test_audio(self, service):
        """Test transcription with generated test audio."""
        audio_file = self.test_create_test_audio()
        
        try:
            result = service.transcribe(
                file_path=audio_file,
                include_timestamps=True,
                include_confidence=True
            )
            
            assert isinstance(result, dict)
            assert "text" in result
            assert "language" in result
            assert "segments" in result
            assert isinstance(result["text"], str)
            
        finally:
            os.unlink(audio_file)


class TestSummarizationService:
    """Test cases for SummarizationService."""
    
    @pytest.fixture(scope="class")
    def service(self):
        """Create summarization service instance."""
        return SummarizationService(model_name="t5-small")
    
    def test_service_initialization(self, service):
        """Test service initialization."""
        assert service is not None
        assert service.model is not None
        assert service.tokenizer is not None
        assert service.pipeline is not None
        assert service.model_name == "t5-small"
    
    def test_get_model_info(self, service):
        """Test model info retrieval."""
        info = service.get_model_info()
        
        assert isinstance(info, dict)
        assert "model_name" in info
        assert "device" in info
        assert "summary_types" in info
        assert info["model_name"] == "t5-small"
    
    def test_preprocess_text(self, service):
        """Test text preprocessing."""
        raw_text = "This is   a test   with  extra   spaces and um, you know, filler words."
        processed = service._preprocess_text(raw_text)
        
        assert "  " not in processed  # No double spaces
        assert "um" not in processed.lower()
        assert "you know" not in processed.lower()
    
    def test_chunk_text(self, service):
        """Test text chunking."""
        long_text = TestConfig.SAMPLE_TEXT * 10  # Make it longer
        chunks = service._chunk_text(long_text, max_chunk_length=100)
        
        assert isinstance(chunks, list)
        assert len(chunks) >= 1
        
        # Test that each chunk is within token limit
        for chunk in chunks:
            tokens = service.tokenizer.encode(chunk)
            assert len(tokens) <= 100
    
    def test_extract_key_topics(self, service):
        """Test key topics extraction."""
        topics = service._extract_key_topics(TestConfig.SAMPLE_TEXT)
        
        assert isinstance(topics, list)
        assert len(topics) > 0
        assert all(isinstance(topic, str) for topic in topics)
    
    def test_summarize_brief(self, service):
        """Test brief summarization."""
        result = service.summarize(
            text=TestConfig.SAMPLE_TEXT,
            summary_type="brief",
            include_topics=True
        )
        
        assert isinstance(result, dict)
        assert "summary" in result
        assert "summary_type" in result
        assert "key_topics" in result
        assert "compression_ratio" in result
        assert result["summary_type"] == "brief"
        assert len(result["summary"]) < len(TestConfig.SAMPLE_TEXT)
    
    def test_summarize_detailed(self, service):
        """Test detailed summarization."""
        result = service.summarize(
            text=TestConfig.SAMPLE_TEXT,
            summary_type="detailed",
            include_topics=True
        )
        
        assert isinstance(result, dict)
        assert result["summary_type"] == "detailed"
        assert len(result["summary"]) > 0
    
    def test_summarize_bullet_points(self, service):
        """Test bullet points summarization."""
        result = service.summarize(
            text=TestConfig.SAMPLE_TEXT,
            summary_type="bullet_points",
            include_topics=False
        )
        
        assert isinstance(result, dict)
        assert result["summary_type"] == "bullet_points"
        assert len(result["summary"]) > 0
    
    def test_generate_meeting_summary(self, service):
        """Test comprehensive meeting summary generation."""
        result = service.generate_meeting_summary(TestConfig.SAMPLE_MEETING_TRANSCRIPT)
        
        assert isinstance(result, dict)
        assert "brief_summary" in result
        assert "detailed_summary" in result
        assert "bullet_points" in result
        assert "key_topics" in result
        assert "metrics" in result
        
        assert len(result["brief_summary"]) > 0
        assert len(result["detailed_summary"]) > 0
        assert len(result["bullet_points"]) > 0
        assert isinstance(result["key_topics"], list)


class TestActionExtractionService:
    """Test cases for ActionExtractionService."""
    
    @pytest.fixture(scope="class")
    def service(self):
        """Create action extraction service instance."""
        return ActionExtractionService()
    
    def test_service_initialization(self, service):
        """Test service initialization."""
        assert service is not None
        assert service.nlp is not None
        assert service.matcher is not None
        assert service.phrase_matcher is not None
    
    def test_get_model_info(self, service):
        """Test model info retrieval."""
        info = service.get_model_info()
        
        assert isinstance(info, dict)
        assert "model_name" in info
        assert "pipeline_components" in info
        assert "supported_entities" in info
        assert "pattern_count" in info
    
    def test_extract_entities(self, service):
        """Test entity extraction."""
        doc = service.nlp(TestConfig.SAMPLE_TEXT)
        entities = service._extract_entities(doc)
        
        assert isinstance(entities, dict)
        assert "PERSON" in entities
        assert "ORG" in entities
        assert "DATE" in entities
        assert isinstance(entities["PERSON"], list)
    
    def test_find_assignees(self, service):
        """Test assignee finding."""
        text = "John will prepare the report. Sarah is responsible for the design."
        doc = service.nlp(text)
        assignees = service._find_assignees(text, doc)
        
        assert isinstance(assignees, list)
        assert len(assignees) > 0
    
    def test_find_deadlines(self, service):
        """Test deadline finding."""
        text = "The report is due by Friday. Deadline is next Tuesday."
        doc = service.nlp(text)
        deadlines = service._find_deadlines(text, doc)
        
        assert isinstance(deadlines, list)
        assert len(deadlines) > 0
    
    def test_classify_priority(self, service):
        """Test priority classification."""
        high_priority = "This is urgent and critical"
        medium_priority = "We should do this soon"
        low_priority = "We might consider this eventually"
        
        assert service._classify_priority(high_priority) == "high"
        assert service._classify_priority(medium_priority) == "medium"
        assert service._classify_priority(low_priority) == "low"
    
    def test_calculate_confidence(self, service):
        """Test confidence calculation."""
        action_text = "John will prepare the action item report"
        confidence = service._calculate_confidence(action_text, "action")
        
        assert isinstance(confidence, float)
        assert 0.0 <= confidence <= 1.0
    
    def test_extract_action_items(self, service):
        """Test action item extraction."""
        action_items = service.extract_action_items(TestConfig.SAMPLE_TEXT)
        
        assert isinstance(action_items, list)
        assert len(action_items) > 0
        
        for item in action_items:
            assert hasattr(item, 'text')
            assert hasattr(item, 'priority')
            assert hasattr(item, 'confidence')
            assert isinstance(item.text, str)
            assert item.priority in ["high", "medium", "low"]
            assert 0.0 <= item.confidence <= 1.0
    
    def test_extract_decisions(self, service):
        """Test decision extraction."""
        decisions = service.extract_decisions(TestConfig.SAMPLE_TEXT)
        
        assert isinstance(decisions, list)
        
        for decision in decisions:
            assert hasattr(decision, 'text')
            assert hasattr(decision, 'confidence')
            assert isinstance(decision.text, str)
            assert 0.0 <= decision.confidence <= 1.0
    
    def test_extract_key_points(self, service):
        """Test key points extraction."""
        key_points = service.extract_key_points(TestConfig.SAMPLE_TEXT)
        
        assert isinstance(key_points, list)
        
        for point in key_points:
            assert hasattr(point, 'text')
            assert hasattr(point, 'importance')
            assert isinstance(point.text, str)
            assert point.importance >= 0.0
    
    def test_analyze_meeting(self, service):
        """Test comprehensive meeting analysis."""
        result = service.analyze_meeting(TestConfig.SAMPLE_MEETING_TRANSCRIPT)
        
        assert isinstance(result, dict)
        assert "action_items" in result
        assert "decisions" in result
        assert "key_points" in result
        assert "entities" in result
        assert "statistics" in result
        
        assert isinstance(result["action_items"], list)
        assert isinstance(result["decisions"], list)
        assert isinstance(result["key_points"], list)
        assert isinstance(result["entities"], dict)
        assert isinstance(result["statistics"], dict)


class TestAPIEndpoints:
    """Test cases for FastAPI endpoints."""
    
    @pytest.fixture(scope="class")
    def client(self):
        """Create test client."""
        return TestClient(app)
    
    def test_root_endpoint(self, client):
        """Test root endpoint."""
        response = client.get("/")
        assert response.status_code == 200
        
        data = response.json()
        assert "name" in data
        assert "version" in data
        assert "features" in data
        assert data["name"] == "MeetingMind Backend"
    
    def test_health_endpoint(self, client):
        """Test health check endpoint."""
        response = client.get("/health")
        assert response.status_code == 200
        
        data = response.json()
        assert "status" in data
        assert "services" in data
        assert data["status"] == "healthy"
    
    def test_models_info_endpoint(self, client):
        """Test models info endpoint."""
        response = client.get("/models/info")
        assert response.status_code == 200
        
        data = response.json()
        assert "transcription" in data
        assert "summarization" in data
        assert "action_extraction" in data
    
    def test_summarize_endpoint(self, client):
        """Test summarization endpoint."""
        request_data = {
            "text": TestConfig.SAMPLE_TEXT,
            "summary_type": "brief",
            "include_topics": True
        }
        
        response = client.post("/summarize", json=request_data)
        assert response.status_code == 200
        
        data = response.json()
        assert "summary" in data
        assert "summary_type" in data
        assert "key_topics" in data
    
    def test_summarize_meeting_endpoint(self, client):
        """Test meeting summarization endpoint."""
        request_data = {
            "text": TestConfig.SAMPLE_MEETING_TRANSCRIPT
        }
        
        response = client.post("/summarize/meeting", json=request_data)
        assert response.status_code == 200
        
        data = response.json()
        assert "brief_summary" in data
        assert "detailed_summary" in data
        assert "bullet_points" in data
        assert "key_topics" in data
    
    def test_extract_actions_endpoint(self, client):
        """Test action extraction endpoint."""
        request_data = {
            "text": TestConfig.SAMPLE_TEXT
        }
        
        response = client.post("/extract-actions", json=request_data)
        assert response.status_code == 200
        
        data = response.json()
        assert "action_items" in data
        assert "decisions" in data
        assert "key_points" in data
        assert "entities" in data
        assert "statistics" in data
    
    def test_files_endpoint(self, client):
        """Test files listing endpoint."""
        response = client.get("/files")
        assert response.status_code == 200
        
        data = response.json()
        assert "uploaded_files" in data
        assert "output_files" in data
    
    def test_tasks_endpoint(self, client):
        """Test tasks listing endpoint."""
        response = client.get("/tasks")
        assert response.status_code == 200
        
        data = response.json()
        assert "tasks" in data
        assert "total" in data


class TestIntegration:
    """Integration test cases."""
    
    @pytest.fixture(scope="class")
    def services(self):
        """Create all service instances."""
        return {
            "transcription": TranscriptionService(model_size="tiny"),
            "summarization": SummarizationService(model_name="t5-small"),
            "action_extraction": ActionExtractionService()
        }
    
    def test_full_text_pipeline(self, services):
        """Test complete text processing pipeline."""
        text = TestConfig.SAMPLE_MEETING_TRANSCRIPT
        
        # Step 1: Summarization
        summary_result = services["summarization"].generate_meeting_summary(text)
        assert "detailed_summary" in summary_result
        
        # Step 2: Action extraction
        action_result = services["action_extraction"].analyze_meeting(text)
        assert "action_items" in action_result
        
        # Verify results are coherent
        assert len(summary_result["detailed_summary"]) > 0
        assert len(action_result["action_items"]) > 0
    
    def test_error_handling(self, services):
        """Test error handling in services."""
        # Test with empty text
        empty_result = services["summarization"].summarize(
            text="",
            summary_type="brief"
        )
        assert "summary" in empty_result
        
        # Test with very short text
        short_result = services["action_extraction"].analyze_meeting("Hi.")
        assert "action_items" in short_result
        assert isinstance(short_result["action_items"], list)


def run_performance_tests():
    """Run performance benchmarks."""
    print("\n🚀 Running Performance Tests...")
    
    # Initialize services
    transcription = TranscriptionService(model_size="tiny")
    summarization = SummarizationService(model_name="t5-small")
    action_extraction = ActionExtractionService()
    
    import time
    
    # Test summarization performance
    start_time = time.time()
    summary_result = summarization.summarize(
        text=TestConfig.SAMPLE_MEETING_TRANSCRIPT,
        summary_type="detailed"
    )
    summarization_time = time.time() - start_time
    
    print(f"📝 Summarization: {summarization_time:.2f}s")
    
    # Test action extraction performance
    start_time = time.time()
    action_result = action_extraction.analyze_meeting(TestConfig.SAMPLE_MEETING_TRANSCRIPT)
    action_time = time.time() - start_time
    
    print(f"🎯 Action Extraction: {action_time:.2f}s")
    
    # Print results summary
    print(f"\n📊 Performance Summary:")
    print(f"   Text length: {len(TestConfig.SAMPLE_MEETING_TRANSCRIPT)} chars")
    print(f"   Summary length: {len(summary_result['summary'])} chars")
    print(f"   Action items found: {len(action_result['action_items'])}")
    print(f"   Total processing time: {summarization_time + action_time:.2f}s")


def main():
    """Main test runner."""
    import argparse
    
    parser = argparse.ArgumentParser(description="MeetingMind Test Suite")
    parser.add_argument("--performance", "-p", action="store_true", help="Run performance tests")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose output")
    parser.add_argument("--coverage", "-c", action="store_true", help="Run with coverage")
    
    args = parser.parse_args()
    
    if args.performance:
        run_performance_tests()
        return
    
    # Build pytest arguments
    pytest_args = [__file__]
    
    if args.verbose:
        pytest_args.append("-v")
    
    if args.coverage:
        pytest_args.extend(["--cov=services", "--cov=main", "--cov-report=html"])
    
    # Run tests
    exit_code = pytest.main(pytest_args)
    
    if exit_code == 0:
        print("\n✅ All tests passed!")
    else:
        print("\n❌ Some tests failed!")
    
    return exit_code


if __name__ == "__main__":
    sys.exit(main())

