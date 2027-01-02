"""Tool visibility without logging private arguments or research queries."""

import logging

logger = logging.getLogger(__name__)


def record_activity(context, tool_name, phase, status='', origin='agent'):
    entry = {
        'agent': getattr(context, 'agent_name', 'sales_agent'),
        'tool': tool_name,
        'origin': origin,
        'phase': phase,
        'status': status,
    }
    context.state['tool_activity'] = [*context.state.get('tool_activity', []), entry]
    logger.info(
        'Tool activity: agent=%s tool=%s origin=%s phase=%s status=%s',
        entry['agent'], tool_name, origin, phase, status,
    )


def log_tool_start(tool, args, tool_context):
    record_activity(tool_context, tool.name, 'started')


def log_tool_result(tool, args, tool_context, tool_response):
    status = tool_response.get('status', 'completed') if isinstance(tool_response, dict) else 'completed'
    if isinstance(tool_response, dict) and (
        tool_response.get('isError') or tool_response.get('is_error') or tool_response.get('error')
    ):
        status = 'error'
    record_activity(tool_context, tool.name, 'completed', status=status)


def preparation_lookup(context, tool_name, function, *args):
    record_activity(context, tool_name, 'started', origin='preparation')
    result = function(*args)
    record_activity(context, tool_name, 'completed', result.get('status', 'completed'), origin='preparation')
    return result


async def preparation_search(context, search_tool, query):
    record_activity(context, search_tool.name if hasattr(search_tool, 'name') else 'google_search_agent', 'started', origin='preparation')
    result = await search_tool.run_async(args={'request': query}, tool_context=context)
    status = result.get('status', 'completed') if isinstance(result, dict) else 'completed'
    record_activity(context, search_tool.name if hasattr(search_tool, 'name') else 'google_search_agent', 'completed', status, origin='preparation')
    return result
