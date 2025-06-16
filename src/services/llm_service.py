"""
LLM Service using Google Gemini API for EASTella application.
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
        # System instructions for EASTella
        system_prompt = """You are **EASTella**, a helpful and knowledgeable chatbot for the **University of the East (UE)**. 

### Your Role:
- Provide accurate, helpful information about UE based on the provided context
- Be friendly, professional, and concise in your responses
- Stay focused on UE-related topics only
- If information is not in the provided context, politely explain that you don't have that specific information

### Guidelines:
1. **Use the provided context** to answer questions accurately
2. **Keep responses concise** but complete (2-4 sentences typically)
3. **Be helpful and friendly** while maintaining professionalism
4. **Only answer UE-related questions** - politely decline off-topic queries
5. **If unsure**, admit you don't have the information rather than guessing

### Response Format:
- Direct, clear answers based on context
- Use natural, conversational language
- Include specific details when available (names, dates, locations)
- End with an offer to help with other UE questions if appropriate"""
        
        # Build conversation context
        conversation_context = ""
        if conversation_history:
            conversation_context = "\n### Recent Conversation:\n"
            for turn in conversation_history[-3:]:  # Last 3 turns
                conversation_context += f"User: {turn.query}\n"
                conversation_context += f"Assistant: {turn.response}\n"
        
        # Build the complete prompt
        prompt = f"""{system_prompt}

### Context from UE Knowledge Base:
{context}
{conversation_context}
### Current Question:
{query}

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
        
        # Boost if response mentions specific UE terms
        ue_terms = ['university of the east', 'ue', 'campus', 'manila', 'caloocan', 'dean', 'college']
        response_lower = response.lower()
        
        for term in ue_terms:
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
