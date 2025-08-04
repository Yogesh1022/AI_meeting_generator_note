# MeetingMind Backend

MeetingMind is a privacy-first AI backend service for meeting intelligence. It provides REST API endpoints for audio transcription, smart summarization, and action item extraction from meeting recordings or voice notes.

## Features

- Audio transcription using OpenAI Whisper
- Smart summarization using HuggingFace T5 model
- Action item extraction using SpaCy and custom rules
- Offline processing ensuring complete privacy
- REST API built with FastAPI
- Background task processing for long-running operations
- Outputs saved in JSON and text formats

## Getting Started

### Prerequisites

- Python 3.11+
- Virtual environment (recommended)

### Installation

1. Clone the repository:

```bash
git clone <repository-url>
cd meetingmind-backend
```

2. Create and activate a virtual environment:

```bash
python -m venv venv
# On Windows
venv\Scripts\activate
# On Unix or MacOS
source venv/bin/activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

### Running the Backend Server

Start the FastAPI backend server:

```bash
python main.py
```

The server will start on `http://0.0.0.0:8000`.

### API Documentation

- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

### Usage

- Upload audio files via `/upload` endpoint
- Transcribe audio via `/transcribe/{file_id}`
- Generate meeting summaries via `/summarize/meeting`
- Extract action items via `/extract-actions`
- Comprehensive analysis via `/analyze-meeting`
- New combined upload and summarize endpoint: `/upload-and-summarize`

### Running the Upload and Summarize Script

You can use the provided script to upload a voice file and generate meeting summaries:

```bash
python upload_and_summarize.py
```

Follow the prompts to provide the voice file path or use the sample meeting text.

### Output

All generated summaries and action items are saved in the `outputs` folder in both JSON and text formats.

## License

This project is licensed under the MIT License.
