"""
Test script for summarization service
"""

import sys
import os
from pathlib import Path

# Add the current directory to the path so we can import services
sys.path.append(str(Path(__file__).parent))

# Import the summarization service
try:
    from services.summarization import SummarizationService
    print("✅ Successfully imported SummarizationService")
except Exception as e:
    print(f"❌ Failed to import SummarizationService: {e}")
    sys.exit(1)

# Read the sample meeting text
try:
    with open("sample_meeting.txt", "r", encoding="utf-8") as f:
        sample_text = f.read()
    print("✅ Successfully read sample meeting text")
except Exception as e:
    print(f"❌ Failed to read sample meeting text: {e}")
    sys.exit(1)

# Initialize the summarization service
try:
    print("🔄 Initializing SummarizationService...")
    service = SummarizationService(model_name="t5-small")
    print("✅ SummarizationService initialized successfully")
except Exception as e:
    print(f"❌ Failed to initialize SummarizationService: {e}")
    sys.exit(1)

# Test the summarization
try:
    print("🔄 Generating meeting summary...")
    result = service.generate_meeting_summary(sample_text)
    print("✅ Meeting summary generated successfully")
    
    # Print the results
    print("\n" + "="*50)
    print("MEETING SUMMARY RESULTS")
    print("="*50)
    
    print("\n📋 BRIEF SUMMARY:")
    print(result["brief_summary"])
    
    print("\n📝 DETAILED SUMMARY:")
    print(result["detailed_summary"])
    
    print("\n🔸 BULLET POINTS:")
    print(result["bullet_points"])
    
    print("\n🏷️ KEY TOPICS:")
    print(", ".join(result["key_topics"]))
    
    print("\n📊 METRICS:")
    print(f"Original length: {result['metrics']['original_length']} characters")
    print(f"Brief compression: {result['metrics']['brief_compression']:.2%}")
    print(f"Detailed compression: {result['metrics']['detailed_compression']:.2%}")
    print(f"Bullet compression: {result['metrics']['bullet_compression']:.2%}")
    
except Exception as e:
    print(f"❌ Failed to generate meeting summary: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n" + "="*50)
print("✅ Test completed successfully!")
print("="*50)
