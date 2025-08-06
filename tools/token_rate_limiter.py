import time
from datetime import datetime, timedelta
from collections import deque
from typing import Any, Deque, Optional
from loguru import logger
import tiktoken
from langchain.schema import Document

class TokenRateLimiter:
    def __init__(self, max_tokens_per_minute:int = 6000):
        """
        Initialize token-based rate limiter
        max_tokens_per_minute: Maximum tokens allowed per minute (default: 6000 for groq (Llama-70b-8192))
        """
        self.max_tokens_per_minute = max_tokens_per_minute
        self.token_usage: Deque[tuple[datetime, int]] = deque()
        self.encoder = tiktoken.encoding_for_model('gpt-3.5-turbo')
    
    def count_tokens(self, text: str) -> int:
        if not isinstance(text, str):
            if isinstance(text, Document):
                text = text.page_content
            elif isinstance(text, list) and all(isinstance(d, Document) for d in text):
                text = " ".join(d.page_content for d in text)
            else:
                text = str(text)
        return len(self.encoder.encode(text))
    
    def get_current_token_usage(self) -> int:
        """
        Calculate current token usage within the last minute.
        """
        now = datetime.now()
        cutoff_time = now - timedelta(minutes=1)
        
        # Remove enteries older than 1 minute
        while self.token_usage and self.token_usage[0][0] < cutoff_time:
            self.token_usage.popleft()
        
        return sum(tokens for _, tokens in self.token_usage)
    
    def wait_if_needed(self, estimated_tokens: int):
        """
        Wait if adding estimated_tokens would exceed the rate limit.
        """
        current_usage = self.get_current_token_usage()
        
        if current_usage + estimated_tokens > self.max_tokens_per_minute:
            # Calculate wait time based on when oldest tokens will expire
            if self.token_usage:
                oldest_time = self.token_usage[0][0]
                wait_seconds = (oldest_time + timedelta(minutes=1) - datetime.now()).total_seconds()
                if wait_seconds > 0:
                    logger.warning(f"Token limit reached. Watiting {wait_seconds:.2f} seconds ...")
                    time.sleep(wait_seconds)
                    # clear expired enteris after waiting
                    self.get_current_token_usage()
    
    def record_usage(self, tokens_used: int):
        """Record token usage"""
        self.token_usage.append((datetime.now(), tokens_used))