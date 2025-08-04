"""
Upload Voice File and Generate Meeting Summaries

This script allows you to upload a voice file and generate meeting summaries
in both text and JSON formats, storing them in the output folder.
"""

import os
import sys
import json
import requests
from pathlib import Path
from datetime import datetime

def upload_file(file_path):
    """Upload a file to the MeetingMind backend."""
    url = "http://localhost:8000/upload"
    
    try:
        with open(file_path, 'rb') as f:
            files = {'file': (os.path.basename(file_path), f)}
            response = requests.post(url, files=files)
            
        if response.status_code == 200:
            return response.json()
        else:
            print(f"Upload failed with status code {response.status_code}")
            print(response.text)
            return None
            
    except Exception as e:
        print(f"Error uploading file: {e}")
        return None

def transcribe_file(file_id, language=None):
    """Transcribe the uploaded file."""
    url = f"http://localhost:8000/transcribe/{file_id}"
    
    data = {}
    if language:
        data['language'] = language
    
    try:
        response = requests.post(url, json=data)
        
        if response.status_code == 200:
            return response.json()
        else:
            print(f"Transcription failed with status code {response.status_code}")
            print(response.text)
            return None
            
    except Exception as e:
        print(f"Error transcribing file: {e}")
        return None

def get_task_status(task_id):
    """Get the status of a background task."""
    url = f"http://localhost:8000/tasks/{task_id}"
    
    try:
        response = requests.get(url)
        
        if response.status_code == 200:
            return response.json()
        else:
            print(f"Failed to get task status with status code {response.status_code}")
            print(response.text)
            return None
            
    except Exception as e:
        print(f"Error getting task status: {e}")
        return None

def summarize_text(text):
    """Generate a meeting summary from text."""
    url = "http://localhost:8000/summarize/meeting"
    
    data = {
        "text": text
    }
    
    try:
        response = requests.post(url, json=data)
        
        if response.status_code == 200:
            return response.json()
        else:
            print(f"Summarization failed with status code {response.status_code}")
            print(response.text)
            return None
            
    except Exception as e:
        print(f"Error summarizing text: {e}")
        return None

def extract_actions(text):
    """Extract action items from text."""
    url = "http://localhost:8000/extract-actions"
    
    data = {
        "text": text
    }
    
    try:
        response = requests.post(url, json=data)
        
        if response.status_code == 200:
            return response.json()
        else:
            print(f"Action extraction failed with status code {response.status_code}")
            print(response.text)
            return None
            
    except Exception as e:
        print(f"Error extracting actions: {e}")
        return None

def save_summary_files(summary_result, action_result, output_dir="outputs"):
    """Save summary results to text and JSON files."""
    # Create output directory if it doesn't exist
    Path(output_dir).mkdir(exist_ok=True)
    
    # Generate timestamp for filenames
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Save JSON summary
    json_file = Path(output_dir) / f"meeting_summary_{timestamp}.json"
    with open(json_file, 'w', encoding='utf-8') as f:
        json.dump({
            "summary": summary_result,
            "actions": action_result,
            "generated_at": datetime.now().isoformat()
        }, f, indent=2, ensure_ascii=False)
    
    # Save text summaries
    if summary_result:
        # Brief summary
        brief_file = Path(output_dir) / f"brief_summary_{timestamp}.txt"
        with open(brief_file, 'w', encoding='utf-8') as f:
            f.write("BRIEF SUMMARY\n")
            f.write("=" * 20 + "\n")
            f.write(summary_result.get("brief_summary", "N/A") + "\n")
        
        # Detailed summary
        detailed_file = Path(output_dir) / f"detailed_summary_{timestamp}.txt"
        with open(detailed_file, 'w', encoding='utf-8') as f:
            f.write("DETAILED SUMMARY\n")
            f.write("=" * 20 + "\n")
            f.write(summary_result.get("detailed_summary", "N/A") + "\n")
        
        # Bullet points
        bullets_file = Path(output_dir) / f"bullet_points_{timestamp}.txt"
        with open(bullets_file, 'w', encoding='utf-8') as f:
            f.write("BULLET POINTS\n")
            f.write("=" * 20 + "\n")
            f.write(summary_result.get("bullet_points", "N/A") + "\n")
        
        # Key topics
        topics_file = Path(output_dir) / f"key_topics_{timestamp}.txt"
        with open(topics_file, 'w', encoding='utf-8') as f:
            f.write("KEY TOPICS\n")
            f.write("=" * 20 + "\n")
            topics = summary_result.get("key_topics", [])
            for topic in topics:
                f.write(f"- {topic}\n")
    
    # Save action items
    if action_result:
        actions_file = Path(output_dir) / f"action_items_{timestamp}.txt"
        with open(actions_file, 'w', encoding='utf-8') as f:
            f.write("ACTION ITEMS\n")
            f.write("=" * 20 + "\n")
            action_items = action_result.get("action_items", [])
            for i, item in enumerate(action_items, 1):
                f.write(f"{i}. {item.get('text', 'N/A')}\n")
                if item.get('assignee'):
                    f.write(f"   Assignee: {item['assignee']}\n")
                if item.get('deadline'):
                    f.write(f"   Deadline: {item['deadline']}\n")
                f.write(f"   Priority: {item['priority']}\n\n")
    
    print(f"Summary files saved to {output_dir}")
    print(f"  - JSON: {json_file.name}")
    print(f"  - Brief: {brief_file.name}")
    print(f"  - Detailed: {detailed_file.name}")
    print(f"  - Bullet Points: {bullets_file.name}")
    print(f"  - Key Topics: {topics_file.name}")
    print(f"  - Action Items: {actions_file.name}")

def main():
    """Main function to upload voice file and generate summaries."""
    print("MeetingMind - Upload Voice File and Generate Summaries")
    print("=" * 55)
    
    # Check if server is running
    try:
        response = requests.get("http://localhost:8000/health")
        if response.status_code != 200:
            print("❌ MeetingMind backend is not running!")
            print("Please start the server with: python main.py")
            return
        else:
            print("✅ MeetingMind backend is running")
    except requests.exceptions.ConnectionError:
        print("❌ MeetingMind backend is not running!")
        print("Please start the server with: python main.py")
        return
    
    # Get file path from user
    file_path = input("Enter the path to your voice file (or 'sample' to use sample_meeting.txt): ").strip()
    
    if file_path.lower() == 'sample':
        file_path = "sample_meeting.txt"
        # Create sample file if it doesn't exist
        if not os.path.exists(file_path):
            sample_text = (
                "Project Status Meeting - Q3 Review\n\n"
                "Attendees: John Smith, Sarah Johnson, Michael Lee, Jennifer Davis\n\n"
                "Agenda:\n"
                "1. Project status updates\n"
                "2. Budget review\n"
                "3. Timeline adjustments\n"
                "4. Resource allocation\n\n"
                "Meeting Notes:\n\n"
                "John reported that the frontend development is 80% complete. The team encountered some challenges with the new authentication system but has found a solution. They expect to finish the remaining components by next Friday.\n\n"
                "Sarah discussed the backend progress, which is running ahead of schedule. The API integration with third-party services is complete, and testing is ongoing. She mentioned that they might be able to deliver their components two weeks early.\n\n"
                "Michael presented the design updates. The team has finalized the user interface for the dashboard and mobile app. They've incorporated feedback from the user testing sessions and made several improvements to the navigation and accessibility features.\n\n"
                "Jennifer provided the financial update. The project is currently 15% under budget due to efficient resource utilization and favorable vendor pricing. She recommended allocating some of the savings to additional testing and quality assurance.\n\n"
                "Action Items:\n"
                "- John to complete frontend development by next Friday\n"
                "- Sarah to begin integration testing next Monday\n"
                "- Michael to prepare final design documentation by Thursday\n"
                "- Jennifer to draft budget reallocation proposal by Wednesday\n"
                "- All team members to review updated project timeline\n\n"
                "Next Meeting: Thursday, October 26"
            )
            
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write(sample_text)
            print(f"Created sample file: {file_path}")
