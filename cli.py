"""
MeetingMind CLI - Command Line Interface

Privacy-first command-line interface for meeting intelligence.
Provides easy access to transcription, summarization, and action extraction.
"""

import os
import sys
import json
import logging
from pathlib import Path
from typing import Optional, List
import click
from datetime import datetime

# Add services to path
sys.path.append(str(Path(__file__).parent))

from services import TranscriptionService, SummarizationService, ActionExtractionService

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Global services
transcription_service = None
summarization_service = None
action_service = None


def init_services(transcription_model: str = "base", summarization_model: str = "t5-small"):
    """Initialize AI services."""
    global transcription_service, summarization_service, action_service
    
    try:
        click.echo("🚀 Initializing MeetingMind services...")
        
        click.echo("📝 Loading transcription service...")
        transcription_service = TranscriptionService(model_size=transcription_model)
        
        click.echo("📄 Loading summarization service...")
        summarization_service = SummarizationService(model_name=summarization_model)
        
        click.echo("🎯 Loading action extraction service...")
        action_service = ActionExtractionService()
        
        click.echo("✅ All services loaded successfully!")
        
    except Exception as e:
        click.echo(f"❌ Failed to initialize services: {e}", err=True)
        sys.exit(1)


def save_result(result: dict, output_file: Optional[str] = None, prefix: str = "result") -> str:
    """Save result to JSON file."""
    if not output_file:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_file = f"{prefix}_{timestamp}.json"
    
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False, default=str)
    
    return str(output_path)


@click.group()
@click.option('--transcription-model', default="base", 
              help='Whisper model size (tiny, base, small, medium, large)')
@click.option('--summarization-model', default="t5-small",
              help='HuggingFace model for summarization')
@click.option('--verbose', '-v', is_flag=True, help='Enable verbose logging')
@click.pass_context
def cli(ctx, transcription_model, summarization_model, verbose):
    """
    MeetingMind CLI - Privacy-first meeting intelligence
    
    Process audio files and text with AI-powered transcription,
    summarization, and action item extraction.
    """
    ctx.ensure_object(dict)
    ctx.obj['transcription_model'] = transcription_model
    ctx.obj['summarization_model'] = summarization_model
    
    if verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    # Initialize services
    init_services(transcription_model, summarization_model)


@cli.command()
@click.argument('audio_file', type=click.Path(exists=True))
@click.option('--language', '-l', help='Language code (e.g., en, es, fr)')
@click.option('--output', '-o', help='Output file path')
@click.option('--format', 'output_format', default='json', 
              type=click.Choice(['json', 'txt', 'srt']),
              help='Output format')
@click.option('--timestamps/--no-timestamps', default=True,
              help='Include timestamps in output')
@click.option('--confidence/--no-confidence', default=True,
              help='Include confidence scores')
@click.option('--chunk-duration', default=300, type=int,
              help='Chunk duration for large files (seconds)')
def transcribe(audio_file, language, output, output_format, timestamps, confidence, chunk_duration):
    """
    Transcribe audio file to text.
    
    AUDIO_FILE: Path to the audio file to transcribe
    """
    click.echo(f"🎙️ Transcribing: {audio_file}")
    
    try:
        # Perform transcription
        result = transcription_service.transcribe(
            file_path=audio_file,
            language=language,
            include_timestamps=timestamps,
            include_confidence=confidence,
            chunk_duration=chunk_duration
        )
        
        # Format output based on requested format
        if output_format == 'txt':
            output_content = result['text']
            if not output:
                output = Path(audio_file).stem + '.txt'
            
            with open(output, 'w', encoding='utf-8') as f:
                f.write(output_content)
                
        elif output_format == 'srt':
            if not result.get('segments'):
                click.echo("⚠️ SRT format requires timestamps. Re-running with timestamps...", err=True)
                result = transcription_service.transcribe(
                    file_path=audio_file,
                    language=language,
                    include_timestamps=True,
                    include_confidence=confidence
                )
            
            if not output:
                output = Path(audio_file).stem + '.srt'
            
            # Generate SRT content
            srt_content = []
            for i, segment in enumerate(result['segments'], 1):
                start_time = format_srt_time(segment['start'])
                end_time = format_srt_time(segment['end'])
                text = segment['text'].strip()
                
                srt_content.append(f"{i}")
                srt_content.append(f"{start_time} --> {end_time}")
                srt_content.append(text)
                srt_content.append("")
            
            with open(output, 'w', encoding='utf-8') as f:
                f.write('\n'.join(srt_content))
                
        else:  # JSON format
            output = save_result(result, output, "transcription")
        
        # Display summary
        click.echo(f"✅ Transcription completed!")
        click.echo(f"📄 Text length: {len(result['text'])} characters")
        click.echo(f"🕐 Duration: {result.get('duration', 'N/A')} seconds")
        click.echo(f"🌍 Language: {result.get('language', 'N/A')}")
        if confidence and result.get('confidence'):
            click.echo(f"📊 Confidence: {result['confidence']:.2%}")
        click.echo(f"💾 Output saved to: {output}")
        
    except Exception as e:
        click.echo(f"❌ Transcription failed: {e}", err=True)
        sys.exit(1)


@cli.command()
@click.argument('text_input')
@click.option('--type', 'summary_type', default='detailed',
              type=click.Choice(['brief', 'detailed', 'bullet_points']),
              help='Type of summary to generate')
@click.option('--output', '-o', help='Output file path')
@click.option('--topics/--no-topics', default=True,
              help='Include key topics extraction')
@click.option('--meeting/--no-meeting', default=False,
              help='Generate comprehensive meeting summary')
def summarize(text_input, summary_type, output, topics, meeting):
    """
    Summarize text content.
    
    TEXT_INPUT: Text to summarize or path to text file
    """
    # Read input text
    if Path(text_input).exists():
        click.echo(f"📖 Reading text from: {text_input}")
        with open(text_input, 'r', encoding='utf-8') as f:
            text = f.read()
    else:
        text = text_input
    
    click.echo(f"📝 Summarizing text ({len(text)} characters)...")
    
    try:
        if meeting:
            # Generate comprehensive meeting summary
            result = summarization_service.generate_meeting_summary(text)
            click.echo("📋 Generated comprehensive meeting summary")
        else:
            # Generate specific type of summary
            result = summarization_service.summarize(
                text=text,
                summary_type=summary_type,
                include_topics=topics
            )
            click.echo(f"📄 Generated {summary_type} summary")
        
        # Save result
        output_file = save_result(result, output, "summary")
        
        # Display summary
        if meeting:
            click.echo(f"📊 Brief summary: {len(result['brief_summary'])} chars")
            click.echo(f"📋 Detailed summary: {len(result['detailed_summary'])} chars")
            click.echo(f"🔸 Bullet points: {len(result['bullet_points'])} chars")
            if result.get('key_topics'):
                click.echo(f"🏷️ Key topics: {', '.join(result['key_topics'][:5])}")
        else:
            click.echo(f"📄 Summary length: {len(result['summary'])} characters")
            click.echo(f"📊 Compression ratio: {result['compression_ratio']:.2%}")
            if result.get('key_topics'):
                click.echo(f"🏷️ Key topics: {', '.join(result['key_topics'][:5])}")
        
        click.echo(f"💾 Output saved to: {output_file}")
        
    except Exception as e:
        click.echo(f"❌ Summarization failed: {e}", err=True)
        sys.exit(1)


@cli.command()
@click.argument('text_input')
@click.option('--output', '-o', help='Output file path')
@click.option('--format', 'output_format', default='json',
              type=click.Choice(['json', 'txt', 'csv']),
              help='Output format')
def extract_actions(text_input, output, output_format):
    """
    Extract action items from text.
    
    TEXT_INPUT: Text to analyze or path to text file
    """
    # Read input text
    if Path(text_input).exists():
        click.echo(f"📖 Reading text from: {text_input}")
        with open(text_input, 'r', encoding='utf-8') as f:
            text = f.read()
    else:
        text = text_input
    
    click.echo(f"🎯 Extracting action items from text ({len(text)} characters)...")
    
    try:
        result = action_service.analyze_meeting(text)
        
        # Format output
        if output_format == 'txt':
            if not output:
                output = "action_items.txt"
            
            with open(output, 'w', encoding='utf-8') as f:
                f.write("ACTION ITEMS\n")
                f.write("=" * 50 + "\n\n")
                
                for i, item in enumerate(result['action_items'], 1):
                    f.write(f"{i}. {item['text']}\n")
                    if item['assignee']:
                        f.write(f"   Assignee: {item['assignee']}\n")
                    if item['deadline']:
                        f.write(f"   Deadline: {item['deadline']}\n")
                    f.write(f"   Priority: {item['priority']}\n")
                    f.write(f"   Confidence: {item['confidence']:.2%}\n\n")
                
                f.write("\nDECISIONS\n")
                f.write("=" * 50 + "\n\n")
                
                for i, decision in enumerate(result['decisions'], 1):
                    f.write(f"{i}. {decision['text']}\n")
                    if decision['stakeholders']:
                        f.write(f"   Stakeholders: {', '.join(decision['stakeholders'])}\n")
                    f.write(f"   Confidence: {decision['confidence']:.2%}\n\n")
                    
        elif output_format == 'csv':
            import csv
            if not output:
                output = "action_items.csv"
            
            with open(output, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                
                # Action items
                writer.writerow(['Type', 'Text', 'Assignee', 'Deadline', 'Priority', 'Confidence'])
                for item in result['action_items']:
                    writer.writerow([
                        'Action Item',
                        item['text'],
                        item['assignee'] or '',
                        item['deadline'] or '',
                        item['priority'],
                        f"{item['confidence']:.2%}"
                    ])
                
                # Decisions
                for decision in result['decisions']:
                    writer.writerow([
                        'Decision',
                        decision['text'],
                        ', '.join(decision['stakeholders']) if decision['stakeholders'] else '',
                        '',
                        '',
                        f"{decision['confidence']:.2%}"
                    ])
                    
        else:  # JSON format
            output = save_result(result, output, "actions")
        
        # Display summary
        click.echo(f"✅ Action extraction completed!")
        click.echo(f"🎯 Action items found: {len(result['action_items'])}")
        click.echo(f"📋 Decisions found: {len(result['decisions'])}")
        click.echo(f"🔑 Key points found: {len(result['key_points'])}")
        click.echo(f"👥 People mentioned: {len(result['entities']['PERSON'])}")
        click.echo(f"💾 Output saved to: {output}")
        
    except Exception as e:
        click.echo(f"❌ Action extraction failed: {e}", err=True)
        sys.exit(1)


@cli.command()
@click.argument('audio_file', type=click.Path(exists=True))
@click.option('--language', '-l', help='Language code (e.g., en, es, fr)')
@click.option('--output', '-o', help='Output directory')
@click.option('--summary-types', multiple=True, default=['detailed'],
              type=click.Choice(['brief', 'detailed', 'bullet_points']),
              help='Types of summaries to generate')
def analyze(audio_file, language, output, summary_types):
    """
    Complete meeting analysis (transcription + summarization + action extraction).
    
    AUDIO_FILE: Path to the audio file to analyze
    """
    click.echo(f"🔍 Starting complete analysis of: {audio_file}")
    
    # Create output directory
    if not output:
        output = f"analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    output_dir = Path(output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    try:
        # Step 1: Transcription
        click.echo("🎙️ Step 1: Transcribing audio...")
        transcription_result = transcription_service.transcribe(
            file_path=audio_file,
            language=language,
            include_timestamps=True,
            include_confidence=True
        )
        
        transcript_file = output_dir / "transcript.json"
        save_result(transcription_result, transcript_file)
        
        # Save plain text transcript
        with open(output_dir / "transcript.txt", 'w', encoding='utf-8') as f:
            f.write(transcription_result['text'])
        
        click.echo(f"✅ Transcription completed ({len(transcription_result['text'])} chars)")
        
        # Step 2: Summarization
        click.echo("📝 Step 2: Generating summaries...")
        summary_result = summarization_service.generate_meeting_summary(
            transcription_result['text']
        )
        
        summary_file = output_dir / "summary.json"
        save_result(summary_result, summary_file)
        
        # Save individual summary files
        with open(output_dir / "summary_brief.txt", 'w', encoding='utf-8') as f:
            f.write(summary_result['brief_summary'])
        
        with open(output_dir / "summary_detailed.txt", 'w', encoding='utf-8') as f:
            f.write(summary_result['detailed_summary'])
        
        with open(output_dir / "summary_bullets.txt", 'w', encoding='utf-8') as f:
            f.write(summary_result['bullet_points'])
        
        click.echo("✅ Summarization completed")
        
        # Step 3: Action Extraction
        click.echo("🎯 Step 3: Extracting action items...")
        action_result = action_service.analyze_meeting(transcription_result['text'])
        
        action_file = output_dir / "actions.json"
        save_result(action_result, action_file)
        
        # Save action items as text
        with open(output_dir / "action_items.txt", 'w', encoding='utf-8') as f:
            f.write("ACTION ITEMS\n")
            f.write("=" * 50 + "\n\n")
            
            for i, item in enumerate(action_result['action_items'], 1):
                f.write(f"{i}. {item['text']}\n")
                if item['assignee']:
                    f.write(f"   Assignee: {item['assignee']}\n")
                if item['deadline']:
                    f.write(f"   Deadline: {item['deadline']}\n")
                f.write(f"   Priority: {item['priority']}\n\n")
        
        click.echo("✅ Action extraction completed")
        
        # Step 4: Generate final report
        click.echo("📊 Step 4: Generating final report...")
        
        final_result = {
            "metadata": {
                "audio_file": str(audio_file),
                "analysis_time": datetime.now().isoformat(),
                "language": transcription_result.get('language'),
                "duration": transcription_result.get('duration')
            },
            "transcription": transcription_result,
            "summary": summary_result,
            "actions": action_result
        }
        
        final_file = output_dir / "complete_analysis.json"
        save_result(final_result, final_file)
        
        # Generate summary report
        with open(output_dir / "REPORT.md", 'w', encoding='utf-8') as f:
            f.write(f"# Meeting Analysis Report\n\n")
            f.write(f"**File:** {audio_file}\n")
            f.write(f"**Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"**Language:** {transcription_result.get('language', 'N/A')}\n")
            f.write(f"**Duration:** {transcription_result.get('duration', 'N/A')} seconds\n\n")
            
            f.write("## Summary\n\n")
            f.write(summary_result['detailed_summary'])
            f.write("\n\n")
            
            f.write("## Key Topics\n\n")
            for topic in summary_result.get('key_topics', []):
                f.write(f"- {topic}\n")
            f.write("\n")
            
            f.write("## Action Items\n\n")
            for i, item in enumerate(action_result['action_items'], 1):
                f.write(f"{i}. **{item['text']}**\n")
                if item['assignee']:
                    f.write(f"   - Assignee: {item['assignee']}\n")
                if item['deadline']:
                    f.write(f"   - Deadline: {item['deadline']}\n")
                f.write(f"   - Priority: {item['priority']}\n\n")
            
            f.write("## Decisions\n\n")
            for i, decision in enumerate(action_result['decisions'], 1):
                f.write(f"{i}. {decision['text']}\n\n")
        
        # Display final summary
        click.echo(f"🎉 Complete analysis finished!")
        click.echo(f"📁 Output directory: {output_dir}")
        click.echo(f"📄 Transcript: {len(transcription_result['text'])} characters")
        click.echo(f"📝 Summaries: {len(summary_types)} types generated")
        click.echo(f"🎯 Action items: {len(action_result['action_items'])}")
        click.echo(f"📋 Decisions: {len(action_result['decisions'])}")
        click.echo(f"👥 People mentioned: {len(action_result['entities']['PERSON'])}")
        
    except Exception as e:
        click.echo(f"❌ Analysis failed: {e}", err=True)
        sys.exit(1)


@cli.command()
def info():
    """Display information about loaded models and capabilities."""
    click.echo("🤖 MeetingMind Model Information\n")
    
    # Transcription service info
    trans_info = transcription_service.get_model_info()
    click.echo("🎙️ Transcription Service:")
    click.echo(f"   Model: {trans_info['model_size']}")
    click.echo(f"   Device: {trans_info['device']}")
    click.echo(f"   GPU Available: {trans_info['gpu_available']}")
    click.echo(f"   Supported Languages: {trans_info['supported_languages']}")
    click.echo(f"   Supported Formats: {', '.join(trans_info['supported_formats'])}")
    click.echo()
    
    # Summarization service info
    sum_info = summarization_service.get_model_info()
    click.echo("📝 Summarization Service:")
    click.echo(f"   Model: {sum_info['model_name']}")
    click.echo(f"   Device: {sum_info['device']}")
    click.echo(f"   GPU Available: {sum_info['gpu_available']}")
    click.echo(f"   Parameters: {sum_info['model_parameters']:,}")
    click.echo(f"   Summary Types: {', '.join(sum_info['summary_types'])}")
    click.echo()
    
    # Action extraction service info
    action_info = action_service.get_model_info()
    click.echo("🎯 Action Extraction Service:")
    click.echo(f"   Model: {action_info['model_name']}")
    click.echo(f"   Pipeline: {', '.join(action_info['pipeline_components'])}")
    click.echo(f"   Entity Types: {len(action_info['supported_entities'])}")
    click.echo(f"   Pattern Rules: {action_info['pattern_count']}")


def format_srt_time(seconds: float) -> str:
    """Format time for SRT subtitle format."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millisecs = int((seconds % 1) * 1000)
    
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millisecs:03d}"


if __name__ == '__main__':
    cli()

