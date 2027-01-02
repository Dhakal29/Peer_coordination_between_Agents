"""Log visible model outputs without dumping internal model metadata."""

import logging

logger = logging.getLogger(__name__)


def log_llm_response(model, response):
    if response.partial or not response.content:
        return
    parts = [part for part in response.content.parts or [] if not part.thought]
    text = ''.join(part.text or '' for part in parts)
    if text:
        logger.info('LLM output [%s]:\n%s', model, text)
    names = [part.function_call.name for part in parts if part.function_call]
    if names:
        logger.info('LLM tool request [%s]: %s', model, ', '.join(names))
