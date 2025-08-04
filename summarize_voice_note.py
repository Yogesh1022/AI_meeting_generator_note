"""
Summarize Voice Note and Save Summary to Output Folder

This script transcribes and summarizes voice notes using the MeetingMind backend.
"""

import sys
import os
import json
from pathlib import Path
from datetime import datetime

# Add the current directory to the path so we can import services
sys.path.append(str(Path(__file__).parent))

# Import services
try:
    from services.transcription import TranscriptionService
    from services.summarization import SummarizationService
    print("✅ Successfully imported services")
except Exception as e:
    print(f"❌ Failed to import services: {e}")
    sys.exit(1)

def create_output_folder():
    """Create output folder if it doesn't exist."""
    output_folder = Path("outputs")
    output_folder.mkdir(exist_ok=True)
    return output_folder

def summarize_text(text, output_folder):
    """Summarize text and save to output folder."""
    try:
        print("🔄 Initializing Summarization Service...")
        summarization_service = SummarizationService(model_name="t5-small")
        
        print("📝 Generating summary...")
        summary_result = summarization_service.generate_meeting_summary(text)
        
        # Create summary filename with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        summary_filename = f"summary_{timestamp}"
        
        # Save detailed summary as JSON
        json_file = output_folder / f"{summary_filename}.json"
        with open(json_file, "w", encoding="utf-8") as f:
            json.dump(summary_result, f, indent=2, ensure_ascii=False, default=str)
        
        # Save human-readable summaries as text files
        brief_file = output_folder / f"{summary_filename}_brief.txt"
        with open(brief_file, "w", encoding="utf-8") as f:
            f.write("BRIEF SUMMARY\n")
            f.write("=" * 20 + "\n")
            f.write(summary_result["brief_summary"])
        
        detailed_file = output_folder / f"{summary_filename}_detailed.txt"
        with open(detailed_file, "w", encoding="utf-8") as f:
            f.write("DETAILED SUMMARY\n")
            f.write("=" * 20 + "\n")
            f.write(summary_result["detailed_summary"])
        
        bullets_file = output_folder / f"{summary_filename}_bullet_points.txt"
        with open(bullets_file, "w", encoding="utf-8") as f:
            f.write("BULLET POINTS\n")
            f.write("=" * 20 + "\n")
            f.write(summary_result["bullet_points"])
        
        # Save key topics
        topics_file = output_folder / f"{summary_filename}_topics.txt"
        with open(topics_file, "w", encoding="utf-8") as f:
            f.write("KEY TOPICS\n")
            f.write("=" * 20 + "\n")
            for topic in summary_result["key_topics"]:
                f.write(f"- {topic}\n")
        
        print(f"✅ Summary saved to {output_folder}")
        print(f"   📄 JSON: {json_file.name}")
        print(f"   📝 Brief: {brief_file.name}")
        print(f"   📚 Detailed: {detailed_file.name}")
        print(f"   🔸 Bullet Points: {bullets_file.name}")
        print(f"   🏷️ Topics: {topics_file.name}")
        
        return summary_result
        
    except Exception as e:
        print(f"❌ Failed to generate summary: {e}")
        import traceback
        traceback.print_exc()
        return None

def main():
    """Main function to summarize voice note."""
    print("🤖 MeetingMind - Voice Note Summarizer")
    print("=" * 40)
    
    # Create output folder
    output_folder = create_output_folder()
    print(f"📁 Output folder: {output_folder}")
    
    # Read sample meeting text (in a real scenario, this would come from transcription)
    sample_file = "sample_meeting.txt"
    if not os.path.exists(sample_file):
        print(f"❌ Sample meeting file '{sample_file}' not found.")
        # Create a sample file for demonstration
        sample_text = """
        Project Status Meeting - Q3 Review
        
        Attendees: John Smith, Sarah Johnson, Michael Lee, Jennifer Davis
        
        Agenda:
        1. Project status updates
        2. Budget review
        3. Timeline adjustments
        4. Resource allocation
        
        Meeting Notes:
        
        John reported that the frontend development is 80% complete. The team encountered some challenges with the new authentication system but has found a solution. They expect to finish the remaining components by next Friday.
        
        Sarah discussed the backend progress, which is running ahead of schedule. The API integration with third-party services is complete, and testing is ongoing. She mentioned that they might be able to deliver their components two weeks early.
        
        Michael presented the design updates. The team has finalized the user interface for the dashboard and mobile app. They've incorporated feedback from the user testing sessions and made several improvements to the navigation and accessibility features.
        
        Jennifer provided the financial update. The project is currently 15% under budget due to efficient resource utilization and favorable vendor pricing. She recommended allocating some of the savings to additional testing and quality assurance.
        
        Action Items:
        - John to complete frontend development by next Friday
        - Sarah to begin integration testing next Monday
        - Michael to prepare final design documentation by Thursday
        - Jennifer to draft budget reallocation proposal by Wednesday
        - All team members to review updated project timeline
        
        Next Meeting: Thursday, October 26th at 10:00 AM
        """
        
        with open(sample_file, "w", encoding="utf-8") as f:
            f.write(sample_text.strip())
        print(f"📝 Created sample meeting file: {sample_file}")
    
    # Read meeting text
    print(f"📖 Reading meeting text from '{sample_file}'...")
    try:
        with open(sample_file, "r", encoding="utf-8") as f:
            meeting_text = f.read()
        print(f"✅ Read {len(meeting_text)} characters")
    except Exception as e:
        print(f"❌ Failed to read meeting text: {e}")
        return
    
    # Summarize the text
    summary_result = summarize_text(meeting_text, output_folder)
    
    if summary_result:
        print("\n" + "=" * 40)
        print("📊 SUMMARY STATISTICS")
        print("=" * 40)
        print(f"📝 Original text length: {len(meeting_text)} characters")
        print(f"📊 Compression ratio: {summary_result['metrics']['detailed_compression']:.2%}")
        print(f"🏷️ Key topics: {len(summary_result['key_topics'])}")
        print("✅ Voice note summarization completed successfully!")

if __name__ == "__main__":
    main()
