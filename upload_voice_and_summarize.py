#!/usr/bin/env python3
"""
Enhanced Meeting Voice File Processor

This script provides options to upload voice files and generate comprehensive
meeting summaries stored in JSON format in the output folder.

Features:
- Interactive file selection menu
- Voice file upload and transcription
- Meeting summary generation
- Action items extraction
- JSON output with structured data
- Error handling and progress tracking
"""

import os
import sys
import json
import requests
from pathlib import Path
from datetime import datetime
import time
import mimetypes
from typing import Optional, Dict, Any

class MeetingProcessor:
    """Main class for processing meeting voice files."""
    
    def __init__(self, base_url: str = "http://localhost:8000"):
        self.base_url = base_url
        self.output_dir = Path("outputs")
        self.supported_formats = ['.mp3', '.wav', '.m4a', '.flac', '.ogg', '.aac', '.wma']
        
    def check_server_status(self) -> bool:
        """Check if the MeetingMind backend server is running."""
        try:
            response = requests.get(f"{self.base_url}/health", timeout=5)
            return response.status_code == 200
        except requests.exceptions.RequestException:
            return False
    
    def display_menu(self):
        """Display the main menu options."""
        print("\n" + "=" * 60)
        print("🎙️  MEETING VOICE FILE PROCESSOR")
        print("=" * 60)
        print("Choose an option:")
        print("1. Upload and process a voice file")
        print("2. Use sample meeting text")
        print("3. Browse for voice file")
        print("4. Exit")
        print("-" * 60)
    
    def get_file_choice(self) -> Optional[str]:
        """Get user's file choice through interactive menu."""
        while True:
            self.display_menu()
            choice = input("Enter your choice (1-4): ").strip()
            
            if choice == '1':
                return self._get_manual_file_path()
            elif choice == '2':
                return self._create_sample_file()
            elif choice == '3':
                return self._browse_for_file()
            elif choice == '4':
                print("👋 Goodbye!")
                return None
            else:
                print("❌ Invalid choice. Please enter 1, 2, 3, or 4.")
    
    def _get_manual_file_path(self) -> Optional[str]:
        """Get file path from manual input."""
        file_path = input("\n📁 Enter the full path to your voice file: ").strip().strip('"')
        
        if not os.path.exists(file_path):
            print(f"❌ File not found: {file_path}")
            return None
            
        if not self._is_supported_format(file_path):
            print(f"❌ Unsupported file format. Supported formats: {', '.join(self.supported_formats)}")
            return None
            
        return file_path
    
    def _create_sample_file(self) -> str:
        """Create a sample meeting text file."""
        sample_file = "sample_meeting_transcript.txt"
        sample_content = """
MEETING TRANSCRIPT - Product Development Review
Date: October 25, 2024
Duration: 45 minutes
Attendees: Alex Chen (Product Manager), Sarah Wilson (Lead Developer), Mike Rodriguez (Designer), Lisa Park (QA Lead)

MEETING DISCUSSION:

Alex Chen: Good morning everyone. Let's start with our weekly product development review. Sarah, can you give us an update on the backend development?

Sarah Wilson: Sure Alex. We've made significant progress this week. The user authentication system is now complete and tested. We've also finished the API endpoints for user profile management. The database optimization we discussed last week has improved query performance by about 40%. However, we're facing some challenges with the third-party payment integration. The sandbox environment is working fine, but we're getting timeout errors in the production environment.

Alex Chen: That's concerning about the payment integration. What's the timeline for resolving this?

Sarah Wilson: I'm working with their support team. I expect to have it resolved by Wednesday. Worst case scenario, we might need to implement a fallback payment method temporarily.

Mike Rodriguez: Speaking of user experience, I've completed the new dashboard design mockups. The user testing sessions last week gave us valuable feedback. Users found the previous navigation confusing, so I've simplified it. I've also added dark mode support as requested. The new color scheme improves accessibility and reduces eye strain. I'll need about two more days to finalize the mobile responsive designs.

Lisa Park: From a QA perspective, I've been testing the latest build. The authentication flow is solid, but I found some edge cases in the password reset functionality. There are also some UI inconsistencies on smaller screen sizes that Mike and I need to address. I'm planning to run a full regression test suite once the payment integration is fixed.

Alex Chen: Great updates everyone. Let's talk about our upcoming milestone. We're targeting the beta release for November 15th. Based on what I'm hearing, are we on track?

Sarah Wilson: If we resolve the payment issue by Wednesday, yes. But we should have a contingency plan.

Mike Rodriguez: I can have the designs ready by Friday. That gives us buffer time for any revisions.

Lisa Park: I'll need at least a week for thorough testing once all features are integrated.

Alex Chen: Perfect. Let me outline our action items. Sarah, please prioritize the payment integration and keep me updated daily. Mike, finish the mobile designs by Friday and coordinate with Lisa on the UI issues. Lisa, prepare your test plan for the beta release. I'll reach out to our beta users and schedule the release communication.

Sarah Wilson: Understood. I'll also document the API changes for the development team.

Mike Rodriguez: I'll create a style guide for the new design system while I'm at it.

Lisa Park: I'll set up automated testing for the critical user flows.

Alex Chen: One more thing - our budget review shows we're 12% under budget for this quarter. I'm proposing we use some of those savings for additional security testing and performance optimization.

Lisa Park: That would be great. We could really benefit from a professional penetration test.

Sarah Wilson: And maybe invest in better monitoring tools for production.

Alex Chen: Excellent suggestions. I'll draft a proposal for the additional budget allocation. Anything else we need to discuss?

Mike Rodriguez: Just a quick note - the marketing team wants to review the final designs before we announce the beta. Can we schedule that for early next week?

Alex Chen: Good point. I'll coordinate with marketing. Alright everyone, I think we've covered everything. Great work this week, and let's stay focused on our November 15th target.

END OF TRANSCRIPT
"""
        
        with open(sample_file, 'w', encoding='utf-8') as f:
            f.write(sample_content.strip())
        
        print(f"✅ Created sample file: {sample_file}")
        return sample_file
    
    def _browse_for_file(self) -> Optional[str]:
        """Browse current directory for voice files."""
        current_dir = Path.cwd()
        voice_files = []
        
        for ext in self.supported_formats:
            voice_files.extend(current_dir.glob(f"*{ext}"))
        
        if not voice_files:
            print(f"❌ No supported voice files found in current directory.")
            print(f"Supported formats: {', '.join(self.supported_formats)}")
            return None
        
        print(f"\n📂 Found {len(voice_files)} voice file(s) in current directory:")
        for i, file in enumerate(voice_files, 1):
            file_size = file.stat().st_size / (1024 * 1024)  # MB
            print(f"{i}. {file.name} ({file_size:.1f} MB)")
        
        try:
            choice = int(input(f"\nEnter file number (1-{len(voice_files)}): "))
            if 1 <= choice <= len(voice_files):
                return str(voice_files[choice - 1])
            else:
                print("❌ Invalid file number.")
                return None
        except ValueError:
            print("❌ Please enter a valid number.")
            return None
    
    def _is_supported_format(self, file_path: str) -> bool:
        """Check if the file format is supported."""
        return Path(file_path).suffix.lower() in self.supported_formats
    
    def upload_file(self, file_path: str) -> Optional[Dict[str, Any]]:
        """Upload a file to the MeetingMind backend."""
        print(f"📤 Uploading file: {Path(file_path).name}")
        
        try:
            with open(file_path, 'rb') as f:
                files = {'file': (os.path.basename(file_path), f)}
                response = requests.post(f"{self.base_url}/upload", files=files, timeout=30)
            
            if response.status_code == 200:
                result = response.json()
                print(f"✅ File uploaded successfully. ID: {result.get('file_id')}")
                return result
            else:
                print(f"❌ Upload failed (Status: {response.status_code})")
                print(f"Error: {response.text}")
                return None
                
        except Exception as e:
            print(f"❌ Upload error: {str(e)}")
            return None
    
    def transcribe_file(self, file_id: str, language: str = None) -> Optional[Dict[str, Any]]:
        """Transcribe the uploaded file."""
        print("🎵 Starting transcription...")
        
        data = {}
        if language:
            data['language'] = language
        
        try:
            response = requests.post(
                f"{self.base_url}/transcribe/{file_id}", 
                json=data, 
                timeout=30
            )
            
            if response.status_code == 200:
                return response.json()
            else:
                print(f"❌ Transcription failed (Status: {response.status_code})")
                print(f"Error: {response.text}")
                return None
                
        except Exception as e:
            print(f"❌ Transcription error: {str(e)}")
            return None
    
    def wait_for_task_completion(self, task_id: str, max_wait_time: int = 300) -> Optional[Dict[str, Any]]:
        """Wait for a background task to complete."""
        start_time = time.time()
        last_status = ""
        
        print(f"⏳ Waiting for task completion (ID: {task_id})")
        
        while time.time() - start_time < max_wait_time:
            try:
                response = requests.get(f"{self.base_url}/tasks/{task_id}", timeout=10)
                
                if response.status_code == 200:
                    task_status = response.json()
                    current_status = task_status.get('status', 'unknown')
                    
                    if current_status != last_status:
                        print(f"📊 Status: {current_status} - {task_status.get('message', '')}")
                        last_status = current_status
                    
                    if current_status == 'completed':
                        print("✅ Task completed successfully")
                        return task_status.get('result')
                    elif current_status == 'failed':
                        print(f"❌ Task failed: {task_status.get('error', 'Unknown error')}")
                        return None
                    
                    time.sleep(5)
                else:
                    print(f"❌ Failed to check task status (Status: {response.status_code})")
                    return None
                    
            except Exception as e:
                print(f"❌ Error checking task status: {str(e)}")
                return None
        
        print("⏰ Task timed out")
        return None
    
    def generate_summary(self, text: str) -> Optional[Dict[str, Any]]:
        """Generate a meeting summary from text."""
        print("📝 Generating meeting summary...")
        
        data = {"text": text}
        
        try:
            response = requests.post(
                f"{self.base_url}/summarize/meeting", 
                json=data, 
                timeout=60
            )
            
            if response.status_code == 200:
                print("✅ Meeting summary generated")
                return response.json()
            else:
                print(f"❌ Summary generation failed (Status: {response.status_code})")
                print(f"Error: {response.text}")
                return None
                
        except Exception as e:
            print(f"❌ Summary generation error: {str(e)}")
            return None
    
    def extract_action_items(self, text: str) -> Optional[Dict[str, Any]]:
        """Extract action items from text."""
        print("📋 Extracting action items...")
        
        data = {"text": text}
        
        try:
            response = requests.post(
                f"{self.base_url}/extract-actions", 
                json=data, 
                timeout=30
            )
            
            if response.status_code == 200:
                print("✅ Action items extracted")
                return response.json()
            else:
                print(f"❌ Action extraction failed (Status: {response.status_code})")
                print(f"Error: {response.text}")
                return None
                
        except Exception as e:
            print(f"❌ Action extraction error: {str(e)}")
            return None
    
    def save_results_to_json(self, transcript: str, summary: Dict[str, Any], 
                           actions: Dict[str, Any], original_file: str) -> str:
        """Save all results to a comprehensive JSON file."""
        # Create output directory
        self.output_dir.mkdir(exist_ok=True)
        
        # Generate timestamp and filename
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"meeting_analysis_{timestamp}.json"
        filepath = self.output_dir / filename
        
        # Prepare comprehensive data structure
        output_data = {
            "metadata": {
                "original_file": os.path.basename(original_file),
                "processed_at": datetime.now().isoformat(),
                "timestamp": timestamp,
                "file_size_mb": round(os.path.getsize(original_file) / (1024 * 1024), 2) if os.path.exists(original_file) else 0
            },
            "transcript": {
                "full_text": transcript,
                "word_count": len(transcript.split()) if transcript else 0,
                "character_count": len(transcript) if transcript else 0
            },
            "summary": summary or {},
            "action_items": actions or {},
            "analysis": {
                "has_summary": bool(summary),
                "has_actions": bool(actions and actions.get('action_items')),
                "action_count": len(actions.get('action_items', [])) if actions else 0,
                "key_topics_count": len(summary.get('key_topics', [])) if summary else 0
            }
        }
        
        # Save to JSON file
        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(output_data, f, indent=2, ensure_ascii=False)
            
            print(f"💾 Results saved to: {filepath}")
            print(f"📊 Analysis Summary:")
            print(f"   • File: {output_data['metadata']['original_file']}")
            print(f"   • Transcript: {output_data['transcript']['word_count']} words")
            print(f"   • Action Items: {output_data['analysis']['action_count']}")
            print(f"   • Key Topics: {output_data['analysis']['key_topics_count']}")
            
            return str(filepath)
            
        except Exception as e:
            print(f"❌ Error saving results: {str(e)}")
            return ""
    
    def process_text_file(self, file_path: str) -> bool:
        """Process a text file directly (for sample/transcript files)."""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                text_content = f.read()
            
            print(f"📄 Processing text file: {Path(file_path).name}")
            
            # Generate summary
            summary_result = self.generate_summary(text_content)
            if not summary_result:
                print("⚠️ Summary generation failed, continuing with action extraction...")
            
            # Extract actions
            action_result = self.extract_action_items(text_content)
            if not action_result:
                print("⚠️ Action extraction failed, continuing with available data...")
            
            # Save results
            output_file = self.save_results_to_json(
                text_content, summary_result, action_result, file_path
            )
            
            return bool(output_file)
            
        except Exception as e:
            print(f"❌ Error processing text file: {str(e)}")
            return False
    
    def process_voice_file(self, file_path: str) -> bool:
        """Process a voice file through the complete pipeline."""
        # Upload file
        upload_result = self.upload_file(file_path)
        if not upload_result:
            return False
        
        file_id = upload_result['file_id']
        
        # Transcribe file
        transcribe_result = self.transcribe_file(file_id)
        if not transcribe_result:
            return False
        
        task_id = transcribe_result['task_id']
        
        # Wait for transcription
        transcription_result = self.wait_for_task_completion(task_id)
        if not transcription_result:
            return False
        
        transcript_text = transcription_result.get('text', '')
        if not transcript_text:
            print("❌ No transcript text received")
            return False
        
        print(f"✅ Transcription completed ({len(transcript_text.split())} words)")
        
        # Generate summary
        summary_result = self.generate_summary(transcript_text)
        if not summary_result:
            print("⚠️ Summary generation failed, continuing with action extraction...")
        
        # Extract actions
        action_result = self.extract_action_items(transcript_text)
        if not action_result:
            print("⚠️ Action extraction failed, continuing with available data...")
        
        # Save results
        output_file = self.save_results_to_json(
            transcript_text, summary_result, action_result, file_path
        )
        
        return bool(output_file)
    
    def run(self):
        """Main execution method."""
        print("🚀 Starting Meeting Voice File Processor...")
        
        # Check server status
        if not self.check_server_status():
            print("❌ MeetingMind backend server is not running!")
            print("Please start the server with: python main.py")
            print("Or make sure the server is running on http://localhost:8000")
            return
        
        print("✅ Server is running and ready")
        
        # Get file choice from user
        file_path = self.get_file_choice()
        if not file_path:
            return
        
        # Determine processing method based on file type
        file_ext = Path(file_path).suffix.lower()
        
        if file_ext == '.txt':
            success = self.process_text_file(file_path)
        else:
            success = self.process_voice_file(file_path)
        
        if success:
            print("\n🎉 Processing completed successfully!")
            print(f"📁 Check the '{self.output_dir}' folder for your results.")
        else:
            print("\n❌ Processing failed. Please check the error messages above.")

def main():
    """Entry point of the application."""
    try:
        processor = MeetingProcessor()
        processor.run()
    except KeyboardInterrupt:
        print("\n\n👋 Process interrupted by user. Goodbye!")
    except Exception as e:
        print(f"\n❌ Unexpected error: {str(e)}")
        print("Please check your setup and try again.")

if __name__ == "__main__":
    main()