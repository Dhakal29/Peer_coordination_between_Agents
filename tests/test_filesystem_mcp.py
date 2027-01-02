import json
import unittest
from unittest.mock import AsyncMock, patch

from google.adk.models.google_llm import Gemini
from google.adk.models.lite_llm import LiteLlm
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import InMemoryRunner
from google.genai import types

from my_agent.agent import root_agent
from my_agent.filesystem_tools import create_filesystem_toolset, DOCUMENTS_ROOT, PROJECT_ROOT, FILESYSTEM_READ_TOOLS


class FilesystemMcpTest(unittest.IsolatedAsyncioTestCase):
    async def test_real_server_reads_documents_and_denies_paths_outside_folder(self):
        toolset = create_filesystem_toolset()
        try:
            tools = {tool.name: tool for tool in await toolset.get_tools()}
            self.assertEqual(set(tools), FILESYSTEM_READ_TOOLS)
            result = await tools['read_text_file'].run_async(
                args={'path': str(DOCUMENTS_ROOT / 'store_policies.md')}, tool_context=None,
            )
            self.assertIn('14 days', str(result))
            denied = await tools['read_text_file'].run_async(
                args={'path': str(PROJECT_ROOT / 'README.md')}, tool_context=None,
            )
            self.assertIn('Access denied', str(denied))
            self.assertNotIn('Peer Collaboration Between Agents', str(denied))
        finally:
            await toolset.close()

    def test_server_configuration_has_readonly_scope_and_no_downloads(self):
        with patch('my_agent.filesystem_tools.McpToolset') as constructor:
            create_filesystem_toolset()
        kwargs = constructor.call_args.kwargs
        params = kwargs['connection_params'].server_params
        self.assertEqual(params.cwd, str(PROJECT_ROOT))
        self.assertIn('--read-only', params.args)
        self.assertIn('--confine-roots', params.args)
        self.assertIn('--offline', params.args)
        self.assertIn('--no-install', params.args)
        self.assertEqual(params.args[-1], str(DOCUMENTS_ROOT))
        self.assertEqual(set(kwargs['tool_filter']), FILESYSTEM_READ_TOOLS)

    async def test_sales_reads_policy_via_mcp_and_buyer_receives_only_public_answer(self):
        runner = InMemoryRunner(agent=root_agent, app_name='my_agent')
        self.addAsyncCleanup(runner.close)
        session = await runner.session_service.create_session(app_name='my_agent', user_id='test')
        calls = []

        async def fake_generate(model, llm_request, stream=False):
            index = len(calls)
            self.assertLess(index, 7, 'MCP result was lost or the conversation did not finish')
            calls.append(index)
            responses = [p.function_response for c in llm_request.contents for p in c.parts or [] if p.function_response]
            if index == 0:
                text = json.dumps({
                    'product_facts': ['Wool Jacket P002'], 'unknowns': ['Return policy'],
                    'customer_profile': {'situation': 'Needs a jacket', 'budget': 'unknown',
                                         'urgency': 'unspecified', 'trust_level': 'unspecified',
                                         'purchase_requirements': ['Return policy'], 'preferences': []},
                    'sales_objective': 'Explain the jacket and supplied store policy.',
                })
            elif index == 1:
                self.assertTrue(FILESYSTEM_READ_TOOLS <= set(llm_request.tools_dict))
                yield LlmResponse(content=types.Content(role='model', parts=[types.Part(
                    function_call=types.FunctionCall(name='list_directory', args={'path': str(DOCUMENTS_ROOT)})
                )]))
                return
            elif index == 2:
                self.assertTrue(any(r.name == 'list_directory' and 'store_policies.md' in str(r.response) for r in responses))
                yield LlmResponse(content=types.Content(role='model', parts=[types.Part(
                    function_call=types.FunctionCall(name='read_text_file', args={'path': str(DOCUMENTS_ROOT / 'store_policies.md')})
                )]))
                return
            elif index == 3:
                self.assertTrue(any(r.name == 'read_text_file' and '14 days' in str(r.response) for r in responses))
                text = 'Sales: The fictional store policy allows unworn items with tags to be returned within 14 days. Source: store_policies.md.'
            elif index == 4:
                self.assertFalse(FILESYSTEM_READ_TOOLS & set(llm_request.tools_dict))
                self.assertFalse(any(r.name in FILESYSTEM_READ_TOOLS for r in responses))
                yield LlmResponse(content=types.Content(role='model', parts=[types.Part(
                    function_call=types.FunctionCall(name='record_customer_assessment', args={
                        'product_id': 'P002', 'met_requirements': ['Return policy'],
                        'unmet_requirements': [], 'unknown_requirements': [],
                        'decision': 'BUY', 'reason': 'The supplied return policy meets the requirement.',
                    })
                )]))
                return
            elif index == 5:
                text = 'Customer: That policy meets my requirement.\nDecision: BUY'
            else:
                text = 'Sales: Agreed on this simulated purchase.\nDecision: BUY'
            yield LlmResponse(content=types.Content(role='model', parts=[types.Part(text=text)]))

        with patch('my_agent.agent.internet_search_tool.run_async', new=AsyncMock(return_value='Offline background.')), patch.object(Gemini, 'generate_content_async', fake_generate), patch.object(LiteLlm, 'generate_content_async', fake_generate):
            async for _ in runner.run_async(
                user_id='test', session_id=session.id,
                new_message=types.Content(role='user', parts=[types.Part(text='Discuss P002 and check the local return policy.')]),
            ):
                pass
        self.assertEqual(len(calls), 7)
        saved = await runner.session_service.get_session(app_name='my_agent', user_id='test', session_id=session.id)
        completed = {entry['tool'] for entry in saved.state['tool_activity']
                     if entry['origin'] == 'agent' and entry['phase'] == 'completed'}
        self.assertTrue({'list_directory', 'read_text_file', 'record_customer_assessment'} <= completed)
        self.assertEqual(saved.state['conversation_outcome'], 'BUY')
