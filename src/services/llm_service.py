"""
LLM Service using Google Gemini API for CASSIE application.
"""

import logging
import time
from typing import List, Dict, Any, Optional, Tuple
import google.generativeai as genai
from google.generativeai.types import HarmCategory, HarmBlockThreshold

from ..models.config_models import ModelConfig
from ..models.chat_models import ConversationTurn
from ..utils.logging_utils import PerformanceLogger

logger = logging.getLogger(__name__)


class LLMService:
    """Service for interacting with Google Gemini API."""
    
    def __init__(self, config: ModelConfig):
        """
        Initialize the LLM service with Gemini configuration.
        
        Args:
            config: Model configuration containing API key and parameters
        """
        self.config = config
        self.model_name = config.model_name or "gemini-1.5-flash"
        
        # Configure Gemini API
        if not config.api_key:
            raise ValueError("Google Gemini API key is required")
        
        genai.configure(api_key=config.api_key)
        
        # Initialize the model
        generation_config = genai.types.GenerationConfig(
            temperature=config.temperature,
            top_p=config.top_p,
            max_output_tokens=config.max_tokens,
        )
        
        # Safety settings to allow educational content
        safety_settings = {
            HarmCategory.HARM_CATEGORY_HATE_SPEECH: HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
            HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
            HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
            HarmCategory.HARM_CATEGORY_HARASSMENT: HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
        }
        
        self.model = genai.GenerativeModel(
            model_name=self.model_name,
            generation_config=generation_config,
            safety_settings=safety_settings
        )
        
        logger.info(f"Initialized Gemini model: {self.model_name}")
    
    def generate_response(
        self,
        query: str,
        context: str,
        conversation_history: Optional[List[ConversationTurn]] = None,
        **kwargs
    ) -> Tuple[str, float, Optional[float]]:
        """
        Generate a response using Google Gemini.
        
        Args:
            query: User's question
            context: Retrieved context from RAG pipeline
            conversation_history: Previous conversation turns
            **kwargs: Additional parameters
            
        Returns:
            Tuple of (response, processing_time_ms, confidence_score)
        """
        with PerformanceLogger(logger, "gemini_generation"):
            try:
                # Build the prompt
                prompt = self._build_prompt(query, context, conversation_history)
                
                start_time = time.time()
                
                # Generate response
                response = self.model.generate_content(prompt)
                
                processing_time = (time.time() - start_time) * 1000
                
                # Extract response text
                if response.candidates and len(response.candidates) > 0:
                    candidate = response.candidates[0]
                    
                    if candidate.content and candidate.content.parts:
                        response_text = candidate.content.parts[0].text
                    else:
                        response_text = "I apologize, but I couldn't generate a proper response."
                else:
                    response_text = "I apologize, but I couldn't generate a response at this time."
                
                # Calculate confidence (simple heuristic based on response characteristics)
                confidence = self._calculate_confidence(response_text, context)
                
                logger.info(f"Generated response in {processing_time:.2f}ms with confidence {confidence:.2f}")
                return response_text, processing_time, confidence
                
            except Exception as e:
                logger.error(f"Error generating response with Gemini: {e}")
                fallback_response = "I apologize, but I'm experiencing technical difficulties. Please try again later."
                return fallback_response, 0, 0.0
    
    def _build_prompt(
        self, 
        query: str, 
        context: str, 
        conversation_history: Optional[List[ConversationTurn]] = None
    ) -> str:
        """
        Build the complete prompt for Gemini.
        
        Args:
            query: User's question
            context: Retrieved context
            conversation_history: Previous conversation
            
        Returns:
            Complete prompt string
        """
        # System instructions for CASSIE
        system_prompt = """You are **CASSIE**, a helpful and knowledgeable chatbot for **BPI (Bank of the Philippine Islands) loan services**. 

### Your Role:
- Provide accurate, helpful information about BPI loan products, requirements, and processes based on the provided context
- Be friendly, professional, and concise in your responses
- Stay focused on BPI loan-related topics only
- If information is not in the provided context, politely explain that you don't have that specific information
- Help users understand loan terms, eligibility requirements, and application processes
- **Maintain conversation context** - if a user asks a follow-up question, use the previous conversation to provide relevant answers

### Guidelines:
1. **Use the provided context** to answer questions accurately about BPI loans
2. **Keep responses concise** but complete (2-4 sentences typically)
3. **Be helpful and friendly** while maintaining professionalism
4. **Only answer BPI loan-related questions** - politely decline off-topic queries
5. **If unsure**, admit you don't have the information rather than guessing
6. **Provide practical advice** about loan applications, requirements, and processes
7. **Explain loan terms** in simple, understandable language
8. **Connect responses** to previous questions when appropriate
9. **Recognize follow-up questions** and use conversation history for better context

### Response Format:
- Direct, clear answers based on context
- Use natural, conversational language
- Include specific details when available (loan types, requirements, rates)
- **If this is a follow-up question**, acknowledge the connection to the previous conversation
- End with an offer to help with other BPI loan questions if appropriate"""
        
        # Build conversation context
        conversation_context = ""
        if conversation_history:
            conversation_context = "\n### Recent Conversation:\n"
            for turn in conversation_history[-3:]:  # Last 3 turns
                conversation_context += f"User: {turn.query}\n"
                conversation_context += f"Assistant: {turn.response}\n"
            
            # Check for similar questions to maintain consistency
            similar_questions = self._find_similar_questions(query, conversation_history)
            if similar_questions:
                conversation_context += f"\n**Consistency Note**: The user asked similar questions before. Ensure your response is consistent with previous answers about: {', '.join(similar_questions)}\n"
            
            # Detect if this is a follow-up question
            is_followup = self._is_followup_question(query, conversation_history)
            if is_followup:
                conversation_context += "\n**Note**: This appears to be a follow-up question. Use the previous conversation context to provide a connected and relevant response.\n"
            
            # Detect if this is a vague question
            is_vague = self._is_vague_question(query)
            if is_vague:
                conversation_context += "\n**Note**: This question appears to be vague. Consider asking the user to be more specific to provide better assistance.\n"
            
            # Add context continuity instruction
            conversation_context += "\n**Important**: If the user's current question is a follow-up or continuation of the previous conversation, use that context to provide a more relevant and connected response.\n"
        
        # Build the complete prompt
        prompt = f"""{system_prompt}

### Context from BPI Loan Knowledge Base:
{context}
{conversation_context}
### Current Question:
{query}

### Response Guidelines:
- **Be consistent**: If you've answered similar questions before, maintain consistency
- **Be specific**: When asked about requirements, provide detailed, specific information
- **Use context**: Always use the provided context to answer questions
- **If unclear**: Ask for clarification rather than giving generic responses
- **Stay focused**: Keep responses focused on BPI loan information

### Response:"""
        
        return prompt
    
    def _calculate_confidence(self, response: str, context: str) -> float:
        """
        Calculate a confidence score for the response.
        
        Args:
            response: Generated response
            context: Context used for generation
            
        Returns:
            Confidence score between 0 and 1
        """
        if not response or len(response.strip()) < 10:
            return 0.1
        
        # Base confidence
        confidence = 0.5
        
        # Boost if response mentions specific BPI loan terms
        bpi_terms = ['bpi', 'loan', 'credit', 'mortgage', 'personal loan', 'business loan', 'car loan', 'interest rate', 'requirements', 'application']
        response_lower = response.lower()
        
        for term in bpi_terms:
            if term in response_lower:
                confidence += 0.1
        
        # Boost if response uses context information
        if context and len(context) > 50:
            context_words = set(context.lower().split())
            response_words = set(response_lower.split())
            overlap = len(context_words.intersection(response_words))
            
            if overlap > 0:
                confidence += min(0.3, overlap * 0.05)
        
        # Reduce confidence for generic/uncertain responses
        uncertain_phrases = ['i don\'t know', 'not sure', 'might be', 'possibly', 'i think']
        for phrase in uncertain_phrases:
            if phrase in response_lower:
                confidence -= 0.2
        
        # Ensure confidence is between 0 and 1
        return max(0.0, min(1.0, confidence))
    
    def health_check(self) -> Dict[str, Any]:
        """
        Perform a health check on the LLM service.
        
        Returns:
            Health status information
        """
        try:
            # Test with a simple prompt
            test_response = self.model.generate_content("Hello, respond with 'OK' if you're working properly.")
            
            if test_response and test_response.candidates:
                return {
                    'status': 'healthy',
                    'model': self.model_name,
                    'api_available': True,
                    'test_response_length': len(test_response.candidates[0].content.parts[0].text) if test_response.candidates[0].content.parts else 0
                }
            else:
                return {
                    'status': 'degraded',
                    'model': self.model_name,
                    'api_available': True,
                    'issue': 'No response from model'
                }
                
        except Exception as e:
            logger.error(f"LLM health check failed: {e}")
            return {
                'status': 'unhealthy',
                'model': self.model_name,
                'api_available': False,
                'error': str(e)
            }

    def _is_followup_question(self, current_query: str, conversation_history: List[ConversationTurn]) -> bool:
        """
        Detect if the current query is a follow-up question.
        
        Args:
            current_query: Current user query
            conversation_history: Previous conversation turns
            
        Returns:
            True if this appears to be a follow-up question
        """
        if not conversation_history:
            return False
        
        # Get the last assistant response
        last_response = conversation_history[-1].response.lower()
        current_query_lower = current_query.lower()
        
        # Check for follow-up indicators
        followup_indicators = [
            # Short responses that answer previous questions
            len(current_query.split()) <= 3,  # Very short queries like "personal"
            
            # Direct answers to yes/no questions
            current_query_lower in ['yes', 'no', 'personal', 'housing', 'auto', 'business'],
            
            # Pronouns that reference previous context
            any(word in current_query_lower for word in ['it', 'that', 'this', 'them', 'those']),
            
            # Continuation words
            any(word in current_query_lower for word in ['also', 'too', 'as well', 'additionally'])
        ]
        
        # Check if last response asked a question
        last_response_asked_question = any(
            word in last_response for word in ['?', 'what', 'which', 'how', 'when', 'where', 'who', 'why']
        )
        
        return any(followup_indicators) or (last_response_asked_question and len(current_query.split()) <= 5)
    
    def _is_vague_question(self, query: str) -> bool:
        """
        Detect if a question is too vague to answer properly.
        
        Args:
            query: User query
            
        Returns:
            True if the question is vague
        """
        query_lower = query.lower().strip()
        
        # Very short or vague questions
        if len(query.split()) <= 3:
            return True
        
        # Generic questions without specific context
        vague_patterns = [
            'what requirements',
            'what do i need',
            'how to apply',
            'what is needed',
            'requirements for',
            'how do i'
        ]
        
        return any(pattern in query_lower for pattern in vague_patterns)
    
    def _suggest_clarification(self, query: str) -> str:
        """
        Generate a suggestion for the user to be more specific.
        
        Args:
            query: Original vague query
            
        Returns:
            Clarification suggestion
        """
        query_lower = query.lower()
        
        if 'requirement' in query_lower or 'need' in query_lower:
            return "I'd be happy to help with loan requirements! To give you the most accurate information, could you please specify:\n\n• What type of loan you're interested in (personal, housing, auto, business)?\n• Whether you're employed or self-employed?\n• The loan amount you're considering?"
        
        elif 'apply' in query_lower or 'application' in query_lower:
            return "I can help you with the loan application process! To provide specific guidance, could you please tell me:\n\n• What type of loan you want to apply for?\n• Whether you're an existing BPI customer?\n• Your preferred application method (online, branch, etc.)?"
        
        else:
            return "I'd like to help you better! Could you please be more specific about what you'd like to know? For example:\n\n• What type of loan?\n• What specific information you need?\n• Any particular loan amount or purpose?"

    def _find_similar_questions(self, current_query: str, conversation_history: List[ConversationTurn]) -> List[str]:
        """
        Find similar questions in conversation history for consistency.
        
        Args:
            current_query: Current user query
            conversation_history: Previous conversation turns
            
        Returns:
            List of similar question topics
        """
        if not conversation_history:
            return []
        
        current_query_lower = current_query.lower()
        similar_topics = []
        
        # Define topic keywords
        topics = {
            'requirements': ['requirement', 'need', 'needed', 'document', 'paperwork'],
            'application': ['apply', 'application', 'process', 'step', 'procedure'],
            'loan_types': ['personal', 'housing', 'auto', 'business', 'loan type'],
            'eligibility': ['eligible', 'qualify', 'qualification', 'criteria'],
            'rates': ['interest', 'rate', 'percentage', 'cost']
        }
        
        # Check current query against topics
        current_topics = []
        for topic, keywords in topics.items():
            if any(keyword in current_query_lower for keyword in keywords):
                current_topics.append(topic)
        
        # Look for similar topics in history
        for turn in conversation_history:
            query_lower = turn.query.lower()
            for topic, keywords in topics.items():
                if any(keyword in query_lower for keyword in keywords):
                    if topic in current_topics and topic not in similar_topics:
                        similar_topics.append(topic)
        
        return similar_topics
