from types import SimpleNamespace
import unittest

from my_agent.tool_activity import log_tool_start, log_tool_result


class ToolActivityTest(unittest.TestCase):
    def test_mcp_error_response_is_reported_as_error(self):
        context = SimpleNamespace(state={}, agent_name='sales_agent')
        log_tool_result(SimpleNamespace(name='read_text_file'), {}, context, {
            'isError': True, 'content': [{'text': 'Access denied'}],
        })
        self.assertEqual(context.state['tool_activity'][-1]['status'], 'error')

    def test_activity_reports_status_without_exposing_private_arguments(self):
        context = SimpleNamespace(state={}, agent_name='customer_agent')
        tool = SimpleNamespace(name='record_customer_assessment')
        with self.assertLogs('my_agent.tool_activity', level='INFO') as captured:
            log_tool_start(tool, {'private_budget': 'PRIVATE_ARGUMENT_MARKER'}, context)
            log_tool_result(tool, {}, context, {'status': 'recorded', 'reason': 'PRIVATE_REASON_MARKER'})
        self.assertNotIn('PRIVATE_ARGUMENT_MARKER', str(captured.output))
        self.assertNotIn('PRIVATE_REASON_MARKER', str(captured.output))
        self.assertNotIn('PRIVATE_ARGUMENT_MARKER', str(context.state['tool_activity']))
        self.assertEqual(context.state['tool_activity'][-1]['status'], 'recorded')
        self.assertEqual(context.state['tool_activity'][-1]['agent'], 'customer_agent')
