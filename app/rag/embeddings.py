from langchain_openai import OpenAIEmbeddings
from langchain_community.embeddings import FakeEmbeddings
from app.config import settings
import logging

logger = logging.getLogger(__name__)


def get_embeddings():
    """Return embeddings model. Falls back to fake embeddings if no API key."""
    if settings.openai_api_key and settings.openai_api_key != "sk-placeholder":
        logger.info(f"Using OpenAI embeddings: {settings.embedding_model}")
        return OpenAIEmbeddings(
            model=settings.embedding_model,
            openai_api_key=settings.openai_api_key,
        )
    else:
        logger.warning("No OpenAI API key found, using FakeEmbeddings for demo")
        return FakeEmbeddings(size=1536)
