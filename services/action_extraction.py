"""
Action Extraction Service using SpaCy and Rule-based Patterns

This service extracts action items, decisions, and key information from meeting transcripts
using natural language processing and pattern matching.
"""

import logging
import re
from typing import Dict, List, Optional, Tuple, Set
from dataclasses import dataclass
from datetime import datetime, timedelta
import spacy
from spacy.matcher import Matcher, PhraseMatcher
from spacy.tokens import Doc, Span, Token

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class ActionItem:
    """Represents an extracted action item."""
    text: str
    assignee: Optional[str]
    deadline: Optional[str]
    priority: str
    category: str
    confidence: float
    context: str
    start_pos: int
    end_pos: int


@dataclass
class Decision:
    """Represents an extracted decision."""
    text: str
    decision_type: str
    stakeholders: List[str]
    confidence: float
    context: str


@dataclass
class KeyPoint:
    """Represents an extracted key point."""
    text: str
    category: str
    importance: float
    entities: List[str]


class ActionExtractionService:
    """
    Privacy-first action extraction service using SpaCy and rule-based patterns.
    
    Features:
    - Offline processing (no external API calls)
    - Action item extraction with assignees and deadlines
    - Decision identification
    - Key points extraction
    - Priority classification
    - Entity recognition (people, organizations, dates)
    - Confidence scoring
    """
    
    def __init__(self, model_name: str = "en_core_web_sm"):
        """
        Initialize the action extraction service.
        
        Args:
            model_name: SpaCy model name
        """
        self.model_name = model_name
        self.nlp = None
        self.matcher = None
        self.phrase_matcher = None
        
        # Action patterns
        self.action_patterns = []
        self.decision_patterns = []
        self.deadline_patterns = []
        self.assignee_patterns = []
        
        # Priority keywords
        self.priority_keywords = {
            "high": ["urgent", "critical", "asap", "immediately", "priority", "important"],
            "medium": ["soon", "next week", "follow up", "should", "need to"],
            "low": ["eventually", "when possible", "consider", "might", "could"]
        }
        
        logger.info(f"Initializing ActionExtractionService with model: {model_name}")
        self._load_model()
        self._setup_patterns()
    
    def _load_model(self) -> None:
        """Load the SpaCy model and initialize matchers."""
        try:
            self.nlp = spacy.load(self.model_name)
            self.matcher = Matcher(self.nlp.vocab)
            self.phrase_matcher = PhraseMatcher(self.nlp.vocab, attr="LOWER")
            
            logger.info(f"Successfully loaded SpaCy model: {self.model_name}")
            
        except OSError:
            logger.error(f"SpaCy model '{self.model_name}' not found. Please install it with:")
            logger.error(f"python -m spacy download {self.model_name}")
            raise
        except Exception as e:
            logger.error(f"Failed to load SpaCy model: {e}")
            raise
    
    def _setup_patterns(self) -> None:
        """Set up pattern matching rules for action extraction."""
        
        # Action item patterns
        action_patterns = [
            # "will do", "need to", "should", etc.
            [{"LOWER": {"IN": ["will", "need", "should", "must", "have"]}},
             {"LOWER": "to", "OP": "?"},
             {"POS": "VERB"}],
            
            # "action:", "todo:", "task:", etc.
            [{"LOWER": {"IN": ["action", "todo", "task", "follow-up"]}},
             {"LOWER": {"IN": [":", "item", "items"]}, "OP": "?"}],
            
            # "X will Y", "X to Y"
            [{"POS": "PROPN", "OP": "+"},
             {"LOWER": {"IN": ["will", "to", "should"]}},
             {"POS": "VERB"}],
            
            # "let's", "we need to", "we should"
            [{"LOWER": {"IN": ["let's", "lets"]}},
             {"POS": "VERB", "OP": "?"}],
            [{"LOWER": "we"},
             {"LOWER": {"IN": ["need", "should", "must", "have"]}},
             {"LOWER": "to", "OP": "?"},
             {"POS": "VERB"}],
            
            # "assigned to", "responsible for"
            [{"LOWER": {"IN": ["assigned", "responsible"]}},
             {"LOWER": {"IN": ["to", "for"]}},
             {"POS": "PROPN", "OP": "+"}],
        ]
        
        for i, pattern in enumerate(action_patterns):
            self.matcher.add(f"ACTION_{i}", [pattern])
        
        # Decision patterns
        decision_patterns = [
            # "decided to", "agreed to", "approved"
            [{"LOWER": {"IN": ["decided", "agreed", "approved", "resolved"]}},
             {"LOWER": "to", "OP": "?"}],
            
            # "decision:", "conclusion:"
            [{"LOWER": {"IN": ["decision", "conclusion", "resolution"]}},
             {"LOWER": ":", "OP": "?"}],
            
            # "we will", "the team will"
            [{"LOWER": {"IN": ["we", "team", "group"]}},
             {"LOWER": "will"}],
        ]
        
        for i, pattern in enumerate(decision_patterns):
            self.matcher.add(f"DECISION_{i}", [pattern])
        
        # Deadline patterns
        deadline_patterns = [
            # "by Friday", "due Monday", "deadline Tuesday"
            [{"LOWER": {"IN": ["by", "due", "deadline", "before"]}},
             {"ENT_TYPE": "DATE", "OP": "?"},
             {"POS": "PROPN", "OP": "?"}],
            
            # "next week", "end of month"
            [{"LOWER": {"IN": ["next", "end"]}},
             {"LOWER": {"IN": ["week", "month", "quarter", "year", "of"]}},
             {"LOWER": {"IN": ["week", "month", "quarter", "year"]}, "OP": "?"}],
            
            # Specific dates
            [{"ENT_TYPE": "DATE"}],
        ]
        
        for i, pattern in enumerate(deadline_patterns):
            self.matcher.add(f"DEADLINE_{i}", [pattern])
        
        # Common assignee phrases
        assignee_phrases = [
            "john will", "sarah to", "team lead", "project manager",
            "assigned to", "responsible for", "owner:", "lead:"
        ]
        
        assignee_docs = [self.nlp(phrase) for phrase in assignee_phrases]
        self.phrase_matcher.add("ASSIGNEE", assignee_docs)
    
    def _extract_entities(self, doc: Doc) -> Dict[str, List[str]]:
        """
        Extract named entities from the document.
        
        Args:
            doc: SpaCy document
            
        Returns:
            Dictionary of entity types and their values
        """
        entities = {
            "PERSON": [],
            "ORG": [],
            "DATE": [],
            "TIME": [],
            "MONEY": [],
            "PRODUCT": []
        }
        
        for ent in doc.ents:
            if ent.label_ in entities:
                entities[ent.label_].append(ent.text.strip())
        
        # Remove duplicates while preserving order
        for key in entities:
            entities[key] = list(dict.fromkeys(entities[key]))
        
        return entities
    
    def _find_assignees(self, text: str, doc: Doc) -> List[str]:
        """
        Find potential assignees in the text.
        
        Args:
            text: Original text
            doc: SpaCy document
            
        Returns:
            List of potential assignees
        """
        assignees = []
        
        # Extract people from named entities
        for ent in doc.ents:
            if ent.label_ == "PERSON":
                assignees.append(ent.text.strip())
        
        # Look for common assignment patterns
        assignment_patterns = [
            r"(\w+)\s+(?:will|to|should)\s+\w+",
            r"assigned\s+to\s+(\w+)",
            r"(\w+)\s+is\s+responsible",
            r"(\w+)\s+owns?\s+this",
            r"(\w+):\s*(?:action|task|todo)"
        ]
        
        for pattern in assignment_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                assignee = match.group(1).strip()
                if assignee.lower() not in ["we", "they", "it", "this", "that"]:
                    assignees.append(assignee.title())
        
        return list(set(assignees))
    
    def _find_deadlines(self, text: str, doc: Doc) -> List[str]:
        """
        Find potential deadlines in the text.
        
        Args:
            text: Original text
            doc: SpaCy document
            
        Returns:
            List of potential deadlines
        """
        deadlines = []
        
        # Extract dates from named entities
        for ent in doc.ents:
            if ent.label_ in ["DATE", "TIME"]:
                deadlines.append(ent.text.strip())
        
        # Look for deadline patterns
        deadline_patterns = [
            r"(?:by|due|before|deadline)\s+([^.!?]+?)(?:[.!?]|$)",
            r"(?:next|this)\s+(week|month|quarter|year)",
            r"end\s+of\s+(week|month|quarter|year)",
            r"(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})",
            r"(monday|tuesday|wednesday|thursday|friday|saturday|sunday)",
            r"(january|february|march|april|may|june|july|august|september|october|november|december)\s+\d{1,2}"
        ]
        
        for pattern in deadline_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                deadline = match.group(1).strip() if match.lastindex else match.group(0).strip()
                deadlines.append(deadline)
        
        return list(set(deadlines))
    
    def _classify_priority(self, text: str) -> str:
        """
        Classify the priority of an action item.
        
        Args:
            text: Action item text
            
        Returns:
            Priority level ("high", "medium", "low")
        """
        text_lower = text.lower()
        
        for priority, keywords in self.priority_keywords.items():
            if any(keyword in text_lower for keyword in keywords):
                return priority
        
        return "medium"  # Default priority
    
    def _calculate_confidence(self, text: str, pattern_type: str) -> float:
        """
        Calculate confidence score for extracted items.
        
        Args:
            text: Extracted text
            pattern_type: Type of pattern matched
            
        Returns:
            Confidence score between 0 and 1
        """
        confidence = 0.5  # Base confidence
        
        # Boost confidence for explicit keywords
        explicit_keywords = {
            "action": ["action", "task", "todo", "follow-up", "assigned"],
            "decision": ["decided", "agreed", "approved", "resolved", "conclusion"],
            "deadline": ["by", "due", "deadline", "before"]
        }
        
        text_lower = text.lower()
        
        if pattern_type in explicit_keywords:
            keyword_matches = sum(1 for keyword in explicit_keywords[pattern_type] 
                                if keyword in text_lower)
            confidence += keyword_matches * 0.2
        
        # Boost for proper sentence structure
        if re.search(r'^[A-Z].*[.!?]$', text.strip()):
            confidence += 0.1
        
        # Reduce for very short or very long text
        text_length = len(text.split())
        if text_length < 3:
            confidence -= 0.2
        elif text_length > 50:
            confidence -= 0.1
        
        return min(max(confidence, 0.0), 1.0)
    
    def _extract_context(self, text: str, start: int, end: int, window: int = 100) -> str:
        """
        Extract context around an action item.
        
        Args:
            text: Full text
            start: Start position of action item
            end: End position of action item
            window: Context window size
            
        Returns:
            Context text
        """
        context_start = max(0, start - window)
        context_end = min(len(text), end + window)
        
        return text[context_start:context_end].strip()
    
    def extract_action_items(self, text: str) -> List[ActionItem]:
        """
        Extract action items from text.
        
        Args:
            text: Input text to analyze
            
        Returns:
            List of extracted action items
        """
        logger.info("Extracting action items")
        
        doc = self.nlp(text)
        matches = self.matcher(doc)
        action_items = []
        
        # Find all potential action items
        for match_id, start, end in matches:
            label = self.nlp.vocab.strings[match_id]
            
            if label.startswith("ACTION_"):
                span = doc[start:end]
                
                # Extend span to capture full sentence
                sent = span.sent
                action_text = sent.text.strip()
                
                # Find assignees and deadlines
                assignees = self._find_assignees(action_text, self.nlp(action_text))
                deadlines = self._find_deadlines(action_text, self.nlp(action_text))
                
                # Classify priority and calculate confidence
                priority = self._classify_priority(action_text)
                confidence = self._calculate_confidence(action_text, "action")
                
                # Extract context
                context = self._extract_context(text, sent.start_char, sent.end_char)
                
                action_item = ActionItem(
                    text=action_text,
                    assignee=assignees[0] if assignees else None,
                    deadline=deadlines[0] if deadlines else None,
                    priority=priority,
                    category="action",
                    confidence=confidence,
                    context=context,
                    start_pos=sent.start_char,
                    end_pos=sent.end_char
                )
                
                action_items.append(action_item)
        
        # Remove duplicates and sort by confidence
        unique_actions = []
        seen_texts = set()
        
        for action in sorted(action_items, key=lambda x: x.confidence, reverse=True):
            if action.text not in seen_texts:
                unique_actions.append(action)
                seen_texts.add(action.text)
        
        logger.info(f"Extracted {len(unique_actions)} action items")
        return unique_actions
    
    def extract_decisions(self, text: str) -> List[Decision]:
        """
        Extract decisions from text.
        
        Args:
            text: Input text to analyze
            
        Returns:
            List of extracted decisions
        """
        logger.info("Extracting decisions")
        
        doc = self.nlp(text)
        matches = self.matcher(doc)
        decisions = []
        
        for match_id, start, end in matches:
            label = self.nlp.vocab.strings[match_id]
            
            if label.startswith("DECISION_"):
                span = doc[start:end]
                sent = span.sent
                decision_text = sent.text.strip()
                
                # Find stakeholders
                stakeholders = self._find_assignees(decision_text, self.nlp(decision_text))
                
                # Calculate confidence
                confidence = self._calculate_confidence(decision_text, "decision")
                
                # Extract context
                context = self._extract_context(text, sent.start_char, sent.end_char)
                
                decision = Decision(
                    text=decision_text,
                    decision_type="general",
                    stakeholders=stakeholders,
                    confidence=confidence,
                    context=context
                )
                
                decisions.append(decision)
        
        # Remove duplicates
        unique_decisions = []
        seen_texts = set()
        
        for decision in sorted(decisions, key=lambda x: x.confidence, reverse=True):
            if decision.text not in seen_texts:
                unique_decisions.append(decision)
                seen_texts.add(decision.text)
        
        logger.info(f"Extracted {len(unique_decisions)} decisions")
        return unique_decisions
    
    def extract_key_points(self, text: str, min_importance: float = 0.5) -> List[KeyPoint]:
        """
        Extract key points from text.
        
        Args:
            text: Input text to analyze
            min_importance: Minimum importance threshold
            
        Returns:
            List of extracted key points
        """
        logger.info("Extracting key points")
        
        doc = self.nlp(text)
        entities = self._extract_entities(doc)
        key_points = []
        
        # Analyze each sentence
        for sent in doc.sents:
            sent_text = sent.text.strip()
            
            if len(sent_text.split()) < 5:  # Skip very short sentences
                continue
            
            # Calculate importance based on various factors
            importance = 0.0
            
            # Boost for entities
            sent_entities = []
            for ent in sent.ents:
                if ent.label_ in ["PERSON", "ORG", "PRODUCT", "MONEY"]:
                    importance += 0.2
                    sent_entities.append(ent.text)
            
            # Boost for numbers and dates
            if re.search(r'\d+', sent_text):
                importance += 0.1
            
            # Boost for important keywords
            important_keywords = [
                "important", "key", "critical", "significant", "major",
                "revenue", "profit", "budget", "target", "goal",
                "increase", "decrease", "growth", "decline"
            ]
            
            keyword_count = sum(1 for keyword in important_keywords 
                              if keyword.lower() in sent_text.lower())
            importance += keyword_count * 0.15
            
            # Boost for sentence position (first and last sentences often important)
            sent_position = list(doc.sents).index(sent)
            total_sents = len(list(doc.sents))
            
            if sent_position == 0 or sent_position == total_sents - 1:
                importance += 0.1
            
            if importance >= min_importance:
                key_point = KeyPoint(
                    text=sent_text,
                    category="general",
                    importance=importance,
                    entities=sent_entities
                )
                key_points.append(key_point)
        
        # Sort by importance
        key_points.sort(key=lambda x: x.importance, reverse=True)
        
        logger.info(f"Extracted {len(key_points)} key points")
        return key_points
    
    def analyze_meeting(self, transcript: str) -> Dict:
        """
        Perform comprehensive analysis of a meeting transcript.
        
        Args:
            transcript: Meeting transcript text
            
        Returns:
            Dictionary containing all extracted information
        """
        logger.info("Starting comprehensive meeting analysis")
        
        # Extract all components
        action_items = self.extract_action_items(transcript)
        decisions = self.extract_decisions(transcript)
        key_points = self.extract_key_points(transcript)
        
        # Extract entities from full text
        doc = self.nlp(transcript)
        entities = self._extract_entities(doc)
        
        # Calculate statistics
        stats = {
            "total_sentences": len(list(doc.sents)),
            "total_words": len([token for token in doc if not token.is_space]),
            "action_items_count": len(action_items),
            "decisions_count": len(decisions),
            "key_points_count": len(key_points),
            "people_mentioned": len(entities["PERSON"]),
            "organizations_mentioned": len(entities["ORG"])
        }
        
        result = {
            "action_items": [
                {
                    "text": item.text,
                    "assignee": item.assignee,
                    "deadline": item.deadline,
                    "priority": item.priority,
                    "confidence": item.confidence
                }
                for item in action_items
            ],
            "decisions": [
                {
                    "text": decision.text,
                    "stakeholders": decision.stakeholders,
                    "confidence": decision.confidence
                }
                for decision in decisions
            ],
            "key_points": [
                {
                    "text": point.text,
                    "importance": point.importance,
                    "entities": point.entities
                }
                for point in key_points[:10]  # Top 10 key points
            ],
            "entities": entities,
            "statistics": stats
        }
        
        logger.info("Meeting analysis completed")
        return result
    
    def get_model_info(self) -> Dict:
        """
        Get information about the loaded model.
        
        Returns:
            Model information dictionary
        """
        return {
            "model_name": self.model_name,
            "pipeline_components": self.nlp.pipe_names,
            "supported_entities": list(self.nlp.get_pipe("ner").labels),
            "pattern_count": len(self.matcher),
            "phrase_pattern_count": len(self.phrase_matcher)
        }


# Example usage and testing
if __name__ == "__main__":
    # Initialize service
    service = ActionExtractionService()
    
    # Print model info
    print("Model Info:", service.get_model_info())
    
    # Example analysis
    sample_transcript = """
    Today's meeting covered several important topics. John will prepare the quarterly report
    by Friday. We decided to increase the marketing budget by 20%. Sarah is responsible for
    coordinating with the design team. The deadline for the project proposal is next Tuesday.
    Action item: Schedule follow-up meeting with stakeholders. We agreed to implement the new
    customer feedback system. Mike should review the technical specifications before the
    next meeting.
    """
    
    result = service.analyze_meeting(sample_transcript)
    print("Action Items:", len(result["action_items"]))
    print("Decisions:", len(result["decisions"]))
    print("Key Points:", len(result["key_points"]))

