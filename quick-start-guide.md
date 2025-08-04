# MeetingMind Backend - 5-Minute Quick Start Guide

Get MeetingMind Backend up and running in just 5 minutes! This guide will have you processing meeting recordings and extracting insights in no time.

## 🚀 Prerequisites (30 seconds)

Ensure you have these installed:
- **Python 3.8+** (`python --version`)
- **Git** (`git --version`)

## 🛠️ Local Installation (3 minutes)

**For development or custom setups:**

```bash
# 1. Clone repository
git clone <repository-url>
cd meetingmind-backend

# 2. Run automated setup
python setup.py

# 3. Start the server
python main.py
```

The setup script will:
- ✅ Check Python version
- ✅ Install all dependencies
- ✅ Download AI models
- ✅ Create directories
- ✅ Test installation
python main.py

## 🧪 Testing Your Setup (1 minute)

### 1. Check API Health
```bash
curl http://localhost:8000/health
```

Expected response:
```json
{
  "status": "healthy",
  "services": {
    "transcription": true,
    "summarization": true,
    "action_extraction": true
  }
}
```

### 2. Test with Sample Text
```bash
curl -X POST "http://localhost:8000/summarize" \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Today we discussed the quarterly results. John will prepare the report by Friday. We decided to increase the marketing budget by 20%. Sarah is responsible for coordinating with the design team.",
    "summary_type": "brief"
  }'
```

### 3. Access Interactive Documentation
Open your browser to: **http://localhost:8000/docs**

You'll see the complete API documentation with interactive testing capabilities!

## 🎯 Your First Meeting Analysis (1 minute)

### Using the Web Interface

1. **Go to**: http://localhost:8000/docs
2. **Find**: `POST /analyze-meeting` endpoint
3. **Click**: "Try it out"
4. **Upload**: Your audio file or paste transcript text
5. **Execute**: Click the blue "Execute" button
6. **Get Results**: Complete analysis with summaries and action items!

### Using Command Line

```bash
# Analyze an audio file
python cli.py analyze meeting.mp3 --output results/

# Or analyze text directly
python cli.py extract-actions "John will prepare the quarterly report by Friday. We decided to increase the marketing budget."
```

## 🎉 What You Get

After processing, you'll receive:

### 📝 **Transcription** (if audio uploaded)
- Complete text transcript
- Timestamps and confidence scores
- Language detection

### 📋 **Smart Summaries**
- Brief overview (50-150 words)
- Detailed summary (200-500 words)
- Bullet point format
- Key topics extraction

### ✅ **Action Items**
- Extracted tasks with assignees
- Deadlines and priorities
- Confidence scores

### 📊 **Decisions & Key Points**
- Important decisions made
- Key discussion points
- People and organizations mentioned

## 🔧 Quick Configuration

### Change AI Models
```bash
# For faster processing (less accurate)
export TRANSCRIPTION_MODEL=tiny
export SUMMARIZATION_MODEL=t5-small

# For better accuracy (slower)
export TRANSCRIPTION_MODEL=base
export SUMMARIZATION_MODEL=t5-base
```

### Enable GPU Acceleration
```bash
# If you have NVIDIA GPU
export ENABLE_GPU=true
```

## 📚 Next Steps
export ENABLE_GPU=true

Now that you're up and running:

1. **📖 Read the full documentation**: `README.md`
2. **🧪 Run the test suite**: `python test.py`
3. **💻 Try the CLI**: `python cli.py --help`
4. **🔧 Customize configuration**: Edit `.env` file
5. **📊 Set up monitoring**: Enable Grafana dashboard

## 🆘 Need Help?

### Common Issues

**Port 8000 already in use?**
```bash
# Use different port
uvicorn main:app --port 8001
```

**Models not downloading?**
```bash
# Manual model download
python -m spacy download en_core_web_sm
```

**Out of memory?**
```bash
# Use smaller models
export TRANSCRIPTION_MODEL=tiny
```

### Get Support

- 📚 **Documentation**: Full README.md
- 🐛 **Issues**: GitHub Issues
- 💬 **Discussions**: GitHub Discussions
- 📧 **Email**: support@meetingmind.ai

## 🎊 Congratulations!

You now have a fully functional, privacy-first AI meeting intelligence system running locally! 

**What makes this special:**
- ✅ **100% Private**: All processing happens on your machine
- ✅ **No Internet Required**: Works completely offline
- ✅ **Enterprise Ready**: Production-grade reliability
- ✅ **Open Source**: Transparent and customizable

Start uploading your meeting recordings and transform them into actionable insights! 🚀

---

**Total setup time**: Under 5 minutes ⏱️  
**Privacy level**: 100% 🔒  
**Awesomeness level**: Over 9000! 🌟

