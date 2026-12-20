"""Web access: account-free web search and page reading. Public URLs only; page content is treated strictly as data, never instructions."""
from .browse import WebClient, WebError, html_to_text, is_public_url

__all__ = ["WebClient", "WebError", "html_to_text", "is_public_url"]
