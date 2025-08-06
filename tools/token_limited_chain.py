import time
from typing import Any, Deque, Optional
from loguru import logger
import backoff
from .token_rate_limiter import TokenRateLimiter


class TokenLimitedChain:
    def __init__(self, chain: Any, rate_limiter: TokenRateLimiter):
        self.chain = chain
        self.rate_limiter = rate_limiter
    
    @backoff.on_exception(
        backoff.expo,
        Exception,
        max_tries=5,
        max_time=300,
        giveup=lambda e: "rate_limit" not in str(e).lower()
    )
    def invoke(self, input_data: dict) -> Any:
        """ Token rate limited invoke with exponential backoff"""
        # Estimate tokens in the input
        input_text = input_data.get("context", "")
        estimated_tokens = self.rate_limiter.count_tokens(input_text)
        
        # Add buffer for potential response tokens 
        estimated_total = estimated_tokens * 2
        
        # wait if needed based on tokens estimate
        self.rate_limiter.wait_if_needed(estimated_total)
        
        try:
            # Make the api call
            response = self.chain.invoke(input_data)
            
            # Record actual token usage (if available in response)
            # Note: Adjust this based on how Groq returns token usage info
            actual_tokens = estimated_total  # Replace with actual token count if available
            self.rate_limiter.record_usage(actual_tokens)
            
            return response
            
        except Exception as e:
            if "rate_limit" in str(e).lower():
                logger.warning(f"Rate limit hit: {str(e)}")
                raise  # Will trigger backoff retry
            raise