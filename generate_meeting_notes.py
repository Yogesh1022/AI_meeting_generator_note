"""
Generate Complete Meeting Notes using MeetingMind Backend

This script demonstrates how to use the MeetingMind backend services to generate
complete meeting notes including summaries, action items, and key points.
"""

import sys
import os
import json
from pathlib import Path
from datetime import datetime

# Add the current directory to the path so we can import services
sys.path.append(str(Path(__file__).parent))

# Import all services
try:
    from services.summarization import SummarizationService
    from services.action_extraction import ActionExtractionService
    print("✅ Successfully imported all services")
except Exception as e:
    print(f"❌ Failed to import services: {e}")
    sys.exit(1)

def read_meeting_text(file_path):
    """Read meeting text from file."""
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()
    except Exception as e:
        print(f"❌ Failed to read meeting text: {e}")
        sys.exit(1)

def generate_meeting_notes(meeting_text, output_dir="meeting_notes"):
    """Generate complete meeting notes from text."""
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    print("🔄 Generating complete meeting notes...")
    
    # Initialize services
    print("🔄 Initializing Summarization Service...")
    summarization_service = SummarizationService(model_name="t5-small")
    
    print("🔄 Initializing Action Extraction Service...")
    action_service = ActionExtractionService()
    
    # Generate meeting summary
    print("📝 Generating meeting summary...")
    summary_result = summarization_service.generate_meeting_summary(meeting_text)
    
    # Extract action items
    print("🎯 Extracting action items...")
    action_result = action_service.analyze_meeting(meeting_text)
    
    # Create comprehensive meeting notes
    meeting_notes = {
        "metadata": {
            "generated_at": datetime.now().isoformat(),
            "source": "MeetingMind Backend",
            "text_length": len(meeting_text)
        },
        "summary": summary_result,
        "action_items": action_result
    }
    
    # Save to JSON file
    json_file = output_path / "meeting_notes.json"
    with open(json_file, "w", encoding="utf-8") as f:
        json.dump(meeting_notes, f, indent=2, ensure_ascii=False, default=str)
    
    # Save human-readable format
    md_file = output_path / "meeting_notes.md"
    with open(md_file, "w", encoding="utf-8") as f:
        f.write("# Meeting Notes\n\n")
        f.write(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        f.write("## Summary\n\n")
        f.write("### Brief Summary\n")
        f.write(summary_result["brief_summary"] + "\n\n")
        
        f.write("### Detailed Summary\n")
        f.write(summary_result["detailed_summary"] + "\n\n")
        
        f.write("### Key Points\n")
        for point in summary_result["bullet_points"].split("\n"):
            if point.strip():
                f.write(f"- {point.strip()}\n")
        f.write("\n")
        
        f.write("## Action Items\n\n")
        for i, item in enumerate(action_result["action_items"], 1):
            f.write(f"{i}. **{item['text']}**\n")
            if item["assignee"]:
                f.write(f"   - Assignee: {item['assignee']}\n")
            if item["deadline"]:
                f.write(f"   - Deadline: {item['deadline']}\n")
            f.write(f"   - Priority: {item['priority']}\n\n")
        
        f.write("## Decisions Made\n\n")
        for i, decision in enumerate(action_result["decisions"], 1):
            f.write(f"{i}. {decision['text']}\n\n")
        
        f.write("## Key Topics\n\n")
        for topic in summary_result["key_topics"]:
            f.write(f"- {topic}\n")
    
    # Save action items as CSV
    csv_file = output_path / "action_items.csv"
    with open(csv_file, "w", encoding="utf-8") as f:
        f.write("Item,Assignee,Deadline,Priority,Confidence\n")
        for item in action_result["action_items"]:
            f.write(f"\"{item['text']}\",")
            f.write(f"\"{item['assignee'] or ''}\",")
            f.write(f"\"{item['deadline'] or ''}\",")
            f.write(f"{item['priority']},")
            f.write(f"{item['confidence']:.2%}\n")
    
    print(f"✅ Meeting notes generated successfully!")
    print(f"📁 Output saved to: {output_path}")
    print(f"📄 JSON file: {json_file}")
    print(f"📝 Markdown file: {md_file}")
    print(f"📊 CSV file: {csv_file}")
    
    return meeting_notes

def main():
    """Main function."""
    print("🤖 MeetingMind - Generate Complete Meeting Notes")
    print("=" * 50)
    
    # Check if sample meeting file exists
    sample_file = "sample_meeting.txt"
    if not os.path.exists(sample_file):
        print(f"❌ Sample meeting file '{sample_file}' not found.")
        print("Please create a sample meeting text file first.")
        return
    
    # Read meeting text
    print(f"📖 Reading meeting text from '{sample_file}'...")
    meeting_text = read_meeting_text(sample_file)
    print(f"✅ Read {len(meeting_text)} characters")
    
    # Generate meeting notes
    meeting_notes = generate_meeting_notes(meeting_text)
    
    # Print summary
    print("\n" + "=" * 50)
    print("📊 GENERATION SUMMARY")
    print("=" * 50)
    print(f"📝 Summary types: 3 (brief, detailed, bullet points)")
    print(f"🎯 Action items found: {len(meeting_notes['action_items']['action_items'])}")
    print(f"📋 Decisions found: {len(meeting_notes['action_items']['decisions'])}")
    print(f"🏷️ Key topics identified: {len(meeting_notes['summary']['key_topics'])}")
    print(f"📊 Original text length: {meeting_notes['metadata']['text_length']} characters")

if __name__ == "__main__":
    main()
