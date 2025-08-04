"""
MeetingMind Backend - FastAPI Application

Privacy-first AI backend service for meeting intelligence.
Provides REST API endpoints for transcription, summarization, and action extraction.
"""

import os
import logging
import tempfile
import uuid
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Union
import asyncio
import aiofiles
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import uvicorn

from services import TranscriptionService, SummarizationService, ActionExtractionService

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Global service instances
transcription_service = None
summarization_service = None
action_service = None

# Configuration
UPLOAD_DIR = Path("uploads")
OUTPUT_DIR = Path("outputs")
MAX_FILE_SIZE = 100 * 1024 * 1024  # 100MB
SUPPORTED_AUDIO_FORMATS = {".mp3", ".wav", ".m4a", ".mp4", ".flac", ".ogg", ".webm"}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager for loading AI models."""
    global transcription_service, summarization_service, action_service
    
    logger.info("Starting MeetingMind Backend...")
    
    # Create directories
    UPLOAD_DIR.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)
    
    # Initialize AI services
    try:
        logger.info("Loading AI models...")
        transcription_service = TranscriptionService(model_size="base")
        summarization_service = SummarizationService(model_name="t5-small")
        action_service = ActionExtractionService()
        logger.info("All AI models loaded successfully")
    except Exception as e:
        logger.error(f"Failed to load AI models: {e}")
        raise
    
    yield
    
    logger.info("Shutting down MeetingMind Backend...")


# Initialize FastAPI app
app = FastAPI(
    title="MeetingMind Backend",
    description="Privacy-first AI backend service for meeting intelligence",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files
app.mount("/static", StaticFiles(directory="outputs"), name="static")


# Pydantic models for request/response
class TranscriptionRequest(BaseModel):
    language: Optional[str] = Field(None, description="Language code (e.g., 'en', 'es')")
    include_timestamps: bool = Field(True, description="Include word-level timestamps")
    include_confidence: bool = Field(True, description="Include confidence scores")
    chunk_duration: int = Field(300, description="Chunk duration for large files (seconds)")


class SummarizationRequest(BaseModel):
    text: str = Field(..., description="Text to summarize")
    summary_type: str = Field("detailed", description="Summary type: brief, detailed, bullet_points")
    include_topics: bool = Field(True, description="Include key topics extraction")


class ActionExtractionRequest(BaseModel):
    text: str = Field(..., description="Text to analyze for action items")


class MeetingAnalysisRequest(BaseModel):
    audio_file_id: Optional[str] = Field(None, description="ID of uploaded audio file")
    transcript_text: Optional[str] = Field(None, description="Direct transcript text")
    language: Optional[str] = Field(None, description="Language code for transcription")
    summary_types: List[str] = Field(["detailed"], description="Types of summaries to generate")


class ProcessingStatus(BaseModel):
    task_id: str
    status: str  # "pending", "processing", "completed", "failed"
    progress: float  # 0.0 to 1.0
    message: str
    result: Optional[Dict] = None
    error: Optional[str] = None
    created_at: datetime
    updated_at: datetime


# In-memory task storage (in production, use Redis or database)
task_storage: Dict[str, ProcessingStatus] = {}


def get_transcription_service() -> TranscriptionService:
    """Dependency to get transcription service."""
    if transcription_service is None:
        raise HTTPException(status_code=503, detail="Transcription service not available")
    return transcription_service


def get_summarization_service() -> SummarizationService:
    """Dependency to get summarization service."""
    if summarization_service is None:
        raise HTTPException(status_code=503, detail="Summarization service not available")
    return summarization_service


def get_action_service() -> ActionExtractionService:
    """Dependency to get action extraction service."""
    if action_service is None:
        raise HTTPException(status_code=503, detail="Action extraction service not available")
    return action_service


async def cleanup_old_files():
    """Background task to clean up old uploaded files."""
    try:
        current_time = datetime.now()
        
        for file_path in UPLOAD_DIR.glob("*"):
            if file_path.is_file():
                file_age = current_time - datetime.fromtimestamp(file_path.stat().st_mtime)
                if file_age.total_seconds() > 3600:  # 1 hour
                    file_path.unlink()
                    logger.info(f"Cleaned up old file: {file_path}")
        
        for file_path in OUTPUT_DIR.glob("*"):
            if file_path.is_file():
                file_age = current_time - datetime.fromtimestamp(file_path.stat().st_mtime)
                if file_age.total_seconds() > 86400:  # 24 hours
                    file_path.unlink()
                    logger.info(f"Cleaned up old output: {file_path}")
                    
    except Exception as e:
        logger.error(f"Error during cleanup: {e}")


def update_task_status(task_id: str, status: str, progress: float = None, 
                      message: str = None, result: Dict = None, error: str = None):
    """Update task status in storage."""
    if task_id in task_storage:
        task = task_storage[task_id]
        task.status = status
        if progress is not None:
            task.progress = progress
        if message is not None:
            task.message = message
        if result is not None:
            task.result = result
        if error is not None:
            task.error = error
        task.updated_at = datetime.now()


# API Endpoints

@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "name": "MeetingMind Backend",
        "version": "1.0.0",
        "description": "Privacy-first AI backend service for meeting intelligence",
        "features": [
            "Audio Transcription (OpenAI Whisper)",
            "Smart Summarization (HuggingFace T5)",
            "Action Item Extraction (SpaCy + Rules)",
            "Complete Privacy (Offline Processing)",
            "REST API with FastAPI",
            "Automatic Documentation"
        ],
        "endpoints": {
            "docs": "/docs",
            "redoc": "/redoc",
            "health": "/health",
            "upload": "/upload",
            "transcribe": "/transcribe",
            "summarize": "/summarize",
            "extract-actions": "/extract-actions",
            "analyze-meeting": "/analyze-meeting"
        }
    }


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "services": {
            "transcription": transcription_service is not None,
            "summarization": summarization_service is not None,
            "action_extraction": action_service is not None
        },
        "system": {
            "upload_dir": UPLOAD_DIR.exists(),
            "output_dir": OUTPUT_DIR.exists()
        }
    }


@app.get("/models/info")
async def get_models_info(
    transcription: TranscriptionService = Depends(get_transcription_service),
    summarization: SummarizationService = Depends(get_summarization_service),
    action: ActionExtractionService = Depends(get_action_service)
):
    """Get information about loaded AI models."""
    return {
        "transcription": transcription.get_model_info(),
        "summarization": summarization.get_model_info(),
        "action_extraction": action.get_model_info()
    }


@app.post("/upload")
async def upload_audio_file(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...)
):
    """Upload audio file for processing."""
    
    # Validate file
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file provided")
    
    file_ext = Path(file.filename).suffix.lower()
    if file_ext not in SUPPORTED_AUDIO_FORMATS:
        raise HTTPException(
            status_code=400, 
            detail=f"Unsupported file format. Supported: {', '.join(SUPPORTED_AUDIO_FORMATS)}"
        )
    
    # Check file size
    content = await file.read()
    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413, 
            detail=f"File too large. Maximum size: {MAX_FILE_SIZE // (1024*1024)}MB"
        )
    
    # Save file
    file_id = str(uuid.uuid4())
    file_path = UPLOAD_DIR / f"{file_id}{file_ext}"
    
    async with aiofiles.open(file_path, 'wb') as f:
        await f.write(content)
    
    # Schedule cleanup
    background_tasks.add_task(cleanup_old_files)
    
    logger.info(f"Uploaded file: {file.filename} -> {file_id}")
    
    return {
        "file_id": file_id,
        "filename": file.filename,
        "size": len(content),
        "format": file_ext,
        "upload_time": datetime.now().isoformat()
    }


@app.post("/transcribe/{file_id}")
async def transcribe_audio(
    file_id: str,
    request: TranscriptionRequest = TranscriptionRequest(),
    background_tasks: BackgroundTasks = BackgroundTasks(),
    transcription: TranscriptionService = Depends(get_transcription_service)
):
    """Transcribe uploaded audio file."""
    
    # Find uploaded file
    file_path = None
    for ext in SUPPORTED_AUDIO_FORMATS:
        potential_path = UPLOAD_DIR / f"{file_id}{ext}"
        if potential_path.exists():
            file_path = potential_path
            break
    
    if not file_path:
        raise HTTPException(status_code=404, detail="Audio file not found")
    
    # Create task
    task_id = str(uuid.uuid4())
    task_storage[task_id] = ProcessingStatus(
        task_id=task_id,
        status="processing",
        progress=0.0,
        message="Starting transcription...",
        created_at=datetime.now(),
        updated_at=datetime.now()
    )
    
    async def transcribe_task():
        try:
            update_task_status(task_id, "processing", 0.1, "Loading audio file...")
            
            result = transcription.transcribe(
                file_path=file_path,
                language=request.language,
                chunk_duration=request.chunk_duration,
                include_timestamps=request.include_timestamps,
                include_confidence=request.include_confidence
            )
            
            update_task_status(task_id, "processing", 0.9, "Saving results...")
            
            # Save transcript to file
            output_file = OUTPUT_DIR / f"transcript_{task_id}.json"
            async with aiofiles.open(output_file, 'w') as f:
                import json
                await f.write(json.dumps(result, indent=2, default=str))
            
            result["output_file"] = f"/static/transcript_{task_id}.json"
            
            update_task_status(task_id, "completed", 1.0, "Transcription completed", result)
            
        except Exception as e:
            logger.error(f"Transcription failed for task {task_id}: {e}")
            update_task_status(task_id, "failed", 0.0, "Transcription failed", error=str(e))
    
    # Start background task
    background_tasks.add_task(transcribe_task)
    
    return {
        "task_id": task_id,
        "status": "processing",
        "message": "Transcription started",
        "check_status_url": f"/tasks/{task_id}"
    }


@app.post("/transcribe")
async def transcribe_direct(
    file: UploadFile = File(...),
    language: Optional[str] = None,
    include_timestamps: bool = True,
    include_confidence: bool = True,
    transcription: TranscriptionService = Depends(get_transcription_service)
):
    """Direct transcription without file upload step."""
    
    # Validate and save file temporarily
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file provided")
    
    file_ext = Path(file.filename).suffix.lower()
    if file_ext not in SUPPORTED_AUDIO_FORMATS:
        raise HTTPException(
            status_code=400, 
            detail=f"Unsupported file format. Supported: {', '.join(SUPPORTED_AUDIO_FORMATS)}"
        )
    
    # Save to temporary file
    with tempfile.NamedTemporaryFile(suffix=file_ext, delete=False) as temp_file:
        content = await file.read()
        temp_file.write(content)
        temp_path = temp_file.name
    
    try:
        result = transcription.transcribe(
            file_path=temp_path,
            language=language,
            include_timestamps=include_timestamps,
            include_confidence=include_confidence
        )
        
        return result
        
    finally:
        # Clean up temporary file
        os.unlink(temp_path)


@app.post("/summarize")
async def summarize_text(
    request: SummarizationRequest,
    summarization: SummarizationService = Depends(get_summarization_service)
):
    """Summarize text content."""
    
    try:
        result = summarization.summarize(
            text=request.text,
            summary_type=request.summary_type,
            include_topics=request.include_topics
        )
        
        return result
        
    except Exception as e:
        logger.error(f"Summarization failed: {e}")
        raise HTTPException(status_code=500, detail=f"Summarization failed: {str(e)}")


@app.post("/summarize/meeting")
async def summarize_meeting(
    request: SummarizationRequest,
    summarization: SummarizationService = Depends(get_summarization_service)
):
    """Generate comprehensive meeting summary with multiple formats."""
    
    try:
        result = summarization.generate_meeting_summary(request.text)
        return result
        
    except Exception as e:
        logger.error(f"Meeting summarization failed: {e}")
        raise HTTPException(status_code=500, detail=f"Meeting summarization failed: {str(e)}")


@app.post("/extract-actions")
async def extract_actions(
    request: ActionExtractionRequest,
    action: ActionExtractionService = Depends(get_action_service)
):
    """Extract action items from text."""
    
    try:
        result = action.analyze_meeting(request.text)
        return result
        
    except Exception as e:
        logger.error(f"Action extraction failed: {e}")
        raise HTTPException(status_code=500, detail=f"Action extraction failed: {str(e)}")


@app.post("/analyze-meeting")
async def analyze_meeting(
    request: MeetingAnalysisRequest,
    background_tasks: BackgroundTasks,
    transcription: TranscriptionService = Depends(get_transcription_service),
    summarization: SummarizationService = Depends(get_summarization_service),
    action: ActionExtractionService = Depends(get_action_service)
):
    """Comprehensive meeting analysis (transcription + summarization + action extraction)."""
    
    # Create task
    task_id = str(uuid.uuid4())
    task_storage[task_id] = ProcessingStatus(
        task_id=task_id,
        status="processing",
        progress=0.0,
        message="Starting meeting analysis...",
        created_at=datetime.now(),
        updated_at=datetime.now()
    )
    
    async def analysis_task():
        try:
            transcript_text = request.transcript_text
            
            # Step 1: Transcription (if audio file provided)
            if request.audio_file_id and not transcript_text:
                update_task_status(task_id, "processing", 0.1, "Transcribing audio...")
                
                # Find audio file
                file_path = None
                for ext in SUPPORTED_AUDIO_FORMATS:
                    potential_path = UPLOAD_DIR / f"{request.audio_file_id}{ext}"
                    if potential_path.exists():
                        file_path = potential_path
                        break
                
                if not file_path:
                    raise Exception("Audio file not found")
                
                transcription_result = transcription.transcribe(
                    file_path=file_path,
                    language=request.language
                )
                transcript_text = transcription_result["text"]
            
            if not transcript_text:
                raise Exception("No transcript text available")
            
            # Step 2: Summarization
            update_task_status(task_id, "processing", 0.4, "Generating summaries...")
            
            summary_result = summarization.generate_meeting_summary(transcript_text)
            
            # Step 3: Action Extraction
            update_task_status(task_id, "processing", 0.7, "Extracting action items...")
            
            action_result = action.analyze_meeting(transcript_text)
            
            # Step 4: Combine results
            update_task_status(task_id, "processing", 0.9, "Finalizing analysis...")
            
            final_result = {
                "transcript": transcript_text if request.audio_file_id else None,
                "summaries": summary_result,
                "action_analysis": action_result,
                "metadata": {
                    "analysis_time": datetime.now().isoformat(),
                    "transcript_length": len(transcript_text),
                    "processing_steps": ["transcription", "summarization", "action_extraction"]
                }
            }
            
            # Save complete analysis
            output_file = OUTPUT_DIR / f"meeting_analysis_{task_id}.json"
            async with aiofiles.open(output_file, 'w') as f:
                import json
                await f.write(json.dumps(final_result, indent=2, default=str))
            
            final_result["output_file"] = f"/static/meeting_analysis_{task_id}.json"
            
            update_task_status(task_id, "completed", 1.0, "Meeting analysis completed", final_result)
            
        except Exception as e:
            logger.error(f"Meeting analysis failed for task {task_id}: {e}")
            update_task_status(task_id, "failed", 0.0, "Meeting analysis failed", error=str(e))
    
    # Start background task
    background_tasks.add_task(analysis_task)
    
    return {
        "task_id": task_id,
        "status": "processing",
        "message": "Meeting analysis started",
        "check_status_url": f"/tasks/{task_id}"
    }


@app.get("/tasks/{task_id}")
async def get_task_status(task_id: str):
    """Get status of a background task."""
    
    if task_id not in task_storage:
        raise HTTPException(status_code=404, detail="Task not found")
    
    return task_storage[task_id]


@app.get("/tasks")
async def list_tasks():
    """List all tasks."""
    return {
        "tasks": list(task_storage.values()),
        "total": len(task_storage)
    }


@app.delete("/tasks/{task_id}")
async def delete_task(task_id: str):
    """Delete a task and its results."""
    
    if task_id not in task_storage:
        raise HTTPException(status_code=404, detail="Task not found")
    
    # Remove from storage
    del task_storage[task_id]
    
    # Clean up output files
    for pattern in [f"transcript_{task_id}.json", f"meeting_analysis_{task_id}.json"]:
        output_file = OUTPUT_DIR / pattern
        if output_file.exists():
            output_file.unlink()
    
    return {"message": "Task deleted successfully"}


@app.get("/files")
async def list_files():
    """List uploaded and output files."""
    
    uploaded_files = []
    for file_path in UPLOAD_DIR.glob("*"):
        if file_path.is_file():
            uploaded_files.append({
                "name": file_path.name,
                "size": file_path.stat().st_size,
                "created": datetime.fromtimestamp(file_path.stat().st_ctime).isoformat()
            })
    
    output_files = []
    for file_path in OUTPUT_DIR.glob("*"):
        if file_path.is_file():
            output_files.append({
                "name": file_path.name,
                "size": file_path.stat().st_size,
                "created": datetime.fromtimestamp(file_path.stat().st_ctime).isoformat(),
                "url": f"/static/{file_path.name}"
            })
    
    return {
        "uploaded_files": uploaded_files,
        "output_files": output_files
    }

@app.post("/upload-and-summarize")
async def upload_and_summarize(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    transcription: TranscriptionService = Depends(get_transcription_service),
    summarization: SummarizationService = Depends(get_summarization_service),
    action: ActionExtractionService = Depends(get_action_service)
):
    """Upload a voice file, transcribe, summarize, extract actions, and save results."""
    
    # Validate file extension
    file_ext = Path(file.filename).suffix.lower()
    if file_ext not in SUPPORTED_AUDIO_FORMATS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format. Supported: {', '.join(SUPPORTED_AUDIO_FORMATS)}"
        )
    
    # Save uploaded file
    file_id = str(uuid.uuid4())
    file_path = UPLOAD_DIR / f"{file_id}{file_ext}"
    content = await file.read()
    async with aiofiles.open(file_path, 'wb') as f:
        await f.write(content)
    
    # Create task id
    task_id = str(uuid.uuid4())
    task_storage[task_id] = ProcessingStatus(
        task_id=task_id,
        status="processing",
        progress=0.0,
        message="Starting upload and summarize task...",
        created_at=datetime.now(),
        updated_at=datetime.now()
    )
    
    async def process_task():
        try:
            update_task_status(task_id, "processing", 0.1, "Transcribing audio...")
            transcription_result = transcription.transcribe(file_path=file_path)
            transcript_text = transcription_result.get("text", "")
            
            update_task_status(task_id, "processing", 0.5, "Generating meeting summary...")
            summary_result = summarization.generate_meeting_summary(transcript_text)
            
            update_task_status(task_id, "processing", 0.7, "Extracting action items...")
            action_result = action.analyze_meeting(transcript_text)
            
            update_task_status(task_id, "processing", 0.9, "Saving results...")
            
            # Save JSON summary
            json_file = OUTPUT_DIR / f"meeting_summary_{task_id}.json"
            async with aiofiles.open(json_file, 'w') as f:
                import json
                await f.write(json.dumps({
                    "summary": summary_result,
                    "actions": action_result,
                    "generated_at": datetime.now().isoformat()
                }, indent=2, default=str))
            
            # Save text summaries
            brief_file = OUTPUT_DIR / f"brief_summary_{task_id}.txt"
            detailed_file = OUTPUT_DIR / f"detailed_summary_{task_id}.txt"
            bullets_file = OUTPUT_DIR / f"bullet_points_{task_id}.txt"
            topics_file = OUTPUT_DIR / f"key_topics_{task_id}.txt"
            actions_file = OUTPUT_DIR / f"action_items_{task_id}.txt"
            
            async with aiofiles.open(brief_file, 'w') as f:
                await f.write("BRIEF SUMMARY\n")
                await f.write("=" * 20 + "\n")
                await f.write(summary_result.get("brief_summary", "N/A") + "\n")
            
            async with aiofiles.open(detailed_file, 'w') as f:
                await f.write("DETAILED SUMMARY\n")
                await f.write("=" * 20 + "\n")
                await f.write(summary_result.get("detailed_summary", "N/A") + "\n")
            
            async with aiofiles.open(bullets_file, 'w') as f:
                await f.write("BULLET POINTS\n")
                await f.write("=" * 20 + "\n")
                await f.write(summary_result.get("bullet_points", "N/A") + "\n")
            
            async with aiofiles.open(topics_file, 'w') as f:
                await f.write("KEY TOPICS\n")
                await f.write("=" * 20 + "\n")
                topics = summary_result.get("key_topics", [])
                for topic in topics:
                    await f.write(f"- {topic}\n")
            
            async with aiofiles.open(actions_file, 'w') as f:
                await f.write("ACTION ITEMS\n")
                await f.write("=" * 20 + "\n")
                action_items = action_result.get("action_items", [])
                for i, item in enumerate(action_items, 1):
                    await f.write(f"{i}. {item.get('text', 'N/A')}\n")
                    if item.get('assignee'):
                        await f.write(f"   Assignee: {item['assignee']}\n")
                    if item.get('deadline'):
                        await f.write(f"   Deadline: {item['deadline']}\n")
                    await f.write(f"   Priority: {item['priority']}\n\n")
            
            update_task_status(task_id, "completed", 1.0, "Upload and summarize task completed", {
                "json_summary": f"/static/{json_file.name}",
                "brief_summary": f"/static/{brief_file.name}",
                "detailed_summary": f"/static/{detailed_file.name}",
                "bullet_points": f"/static/{bullets_file.name}",
                "key_topics": f"/static/{topics_file.name}",
                "action_items": f"/static/{actions_file.name}"
            })
            
        except Exception as e:
            logger.error(f"Upload and summarize task failed: {e}")
            update_task_status(task_id, "failed", 0.0, "Upload and summarize task failed", error=str(e))
    
    background_tasks.add_task(process_task)
    
    return {
        "task_id": task_id,
        "status": "processing",
        "message": "Upload and summarize task started",
        "check_status_url": f"/tasks/{task_id}"
    }


if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )

