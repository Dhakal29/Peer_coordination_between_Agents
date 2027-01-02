import json
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from google.adk.models.google_llm import Gemini
from google.adk.models.lite_llm import LiteLlm
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import InMemoryRunner
from google.adk.tools.google_search_agent_tool import GoogleSearchAgentTool
from google.genai import types

from my_agent.agent import internet_search_tool, root_agent
from my_agent.internet_tools import require_grounded_sources


class InternetSearchTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        filesystem = patch('my_agent.agent.filesystem_toolset.get_tools', new=AsyncMock(return_value=[]))
        filesystem.start()
        self.addCleanup(filesystem.stop)

    async def test_external_tesla_request_reaches_sales_with_sourced_price(self):
        runner = InMemoryRunner(agent=root_agent, app_name='my_agent')
        self.addAsyncCleanup(runner.close)
        session = await runner.session_service.create_session(app_name='my_agent', user_id='test')
        calls = []
        # This amount and URL are fictional test fixtures, not a live Tesla quote.
        source = 'https://example.org/tesla-test-listing'
        fixture = f'Fictional test listing: Model 3 starting purchase price USD 40000, US market, before taxes and fees. Source: {source}'

        async def fake_generate(model, llm_request, stream=False):
            index = len(calls)
            self.assertLess(index, 5)
            calls.append(index)
            if index == 0:
                text = json.dumps({
                    'product_request': {'name': 'Tesla Model 3', 'market': 'US', 'variant': 'unspecified', 'currency': 'USD'},
                    'product_facts': ['Tesla Model 3'], 'unknowns': ['Current manufacturer price'],
                    'customer_profile': {'situation': 'Comparing cars', 'budget': 'PRIVATE_BUDGET_MARKER',
                                         'urgency': 'unspecified', 'trust_level': 'unspecified',
                                         'purchase_requirements': [], 'preferences': []},
                    'sales_objective': 'Discuss the Tesla Model 3 and its current purchase price.',
                })
            elif index == 1:
                query = str(llm_request.contents)
                self.assertIn('Tesla Model 3', query)
                self.assertIn('purchase', query)
                self.assertIn('market: US', query)
                self.assertNotIn('PRIVATE_BUDGET_MARKER', query)
                self.assertTrue(any(tool.google_search is not None for tool in llm_request.config.tools))
                yield LlmResponse(
                    content=types.Content(role='model', parts=[types.Part(text=fixture)]),
                    grounding_metadata=types.GroundingMetadata(grounding_chunks=[
                        types.GroundingChunk(web={'uri': source, 'title': 'Fictional price fixture'})
                    ]),
                )
                return
            elif index == 2:
                instructions = str(llm_request.config.system_instruction)
                self.assertIn('external_product_researched', instructions)
                self.assertIn('40000', instructions)
                self.assertIn(source, instructions)
                self.assertNotIn('PRIVATE_BUDGET_MARKER', instructions)
                text = f'Sales: The test listing shows a US starting purchase price of USD 40000 before taxes and fees: {source}.'
            elif index == 3:
                text = 'Customer: I would like to compare configurations.\nDecision: DEFER'
            else:
                text = 'Sales: We can compare configurations before deciding.\nDecision: DEFER'
            yield LlmResponse(content=types.Content(role='model', parts=[types.Part(text=text)]))

        with patch.object(Gemini, 'generate_content_async', fake_generate), patch.object(LiteLlm, 'generate_content_async', fake_generate):
            async for _ in runner.run_async(
                user_id='test', session_id=session.id,
                new_message=types.Content(role='user', parts=[types.Part(text='Sell a Tesla Model 3 in the US and research its price.')]),
            ):
                pass
        self.assertEqual(len(calls), 5)
        saved = await runner.session_service.get_session(app_name='my_agent', user_id='test', session_id=session.id)
        self.assertEqual(saved.state['sales_preparation']['source_type'], 'external')
        self.assertEqual(saved.state['latest_sales_quote'], {})

    def test_ungrounded_answer_cannot_be_used_as_verified_internet_price(self):
        result = require_grounded_sources(SimpleNamespace(), LlmResponse(
            content=types.Content(role='model', parts=[types.Part(text='Unsupported external price.')])
        ))
        self.assertEqual(json.loads(result.content.parts[0].text)['status'], 'unavailable')

    def test_grounded_answer_keeps_sources(self):
        response = LlmResponse(
            content=types.Content(role='model', parts=[types.Part(text='Mock sourced research.')]),
            grounding_metadata=types.GroundingMetadata(grounding_chunks=[
                types.GroundingChunk(web={'uri': 'https://example.org/source', 'title': 'Mock source'})
            ]),
        )
        self.assertIsNone(require_grounded_sources(SimpleNamespace(), response))

    async def test_sales_can_search_and_receive_results_without_exposing_buyer_context(self):
        runner = InMemoryRunner(agent=root_agent, app_name='my_agent')
        self.addAsyncCleanup(runner.close)
        session = await runner.session_service.create_session(app_name='my_agent', user_id='test')
        calls = []
        source_url = 'https://example.org/wool-care'
        search_text = f'General wool care depends on the care label. Source: {source_url}'

        async def fake_generate(model, llm_request, stream=False):
            index = len(calls)
            self.assertLess(index, 6, 'Search result was lost or the conversation did not stop')
            calls.append(index)
            if index == 0:
                text = json.dumps({
                    'product_facts': ['Wool Jacket P002'], 'unknowns': ['Item-specific care instructions'],
                    'customer_profile': {
                        'situation': 'PRIVATE_BUYER_MARKER', 'budget': 'PRIVATE_BUDGET_MARKER',
                        'trust_level': 'unspecified', 'urgency': 'unspecified',
                        'purchase_requirements': [], 'preferences': [],
                    },
                    'sales_objective': 'Explain the wool jacket and general care guidance.',
                })
            elif index == 1:
                history = str(llm_request.contents)
                self.assertIn('Wool Jacket buying guide', history)
                self.assertNotIn('PRIVATE_BUYER_MARKER', history)
                self.assertNotIn('PRIVATE_BUDGET_MARKER', history)
                self.assertTrue(any(tool.google_search is not None for tool in llm_request.config.tools))
                yield LlmResponse(
                    content=types.Content(role='model', parts=[types.Part(text=search_text)]),
                    grounding_metadata=types.GroundingMetadata(grounding_chunks=[
                        types.GroundingChunk(web={'uri': source_url, 'title': 'Wool care source'})
                    ]),
                )
                return
            elif index == 2:
                self.assertIn('google_search_agent', llm_request.tools_dict)
                self.assertIn(source_url, str(llm_request.config.system_instruction))
                yield LlmResponse(content=types.Content(role='model', parts=[types.Part(
                    function_call=types.FunctionCall(name='google_search_agent', args={
                        'request': 'General wool jacket care guidance',
                    })
                )]))
                return
            elif index == 3:
                history = str(llm_request.contents)
                self.assertIn('General wool jacket care guidance', history)
                self.assertNotIn('PRIVATE_BUYER_MARKER', history)
                self.assertNotIn('PRIVATE_BUDGET_MARKER', history)
                self.assertTrue(any(tool.google_search is not None for tool in llm_request.config.tools))
                yield LlmResponse(
                    content=types.Content(role='model', parts=[types.Part(text=search_text)]),
                    grounding_metadata=types.GroundingMetadata(grounding_chunks=[
                        types.GroundingChunk(web={'uri': source_url, 'title': 'Wool care source'})
                    ]),
                )
                return
            elif index == 4:
                responses = [p.function_response for c in llm_request.contents for p in c.parts or [] if p.function_response]
                self.assertTrue(any(r.name == 'google_search_agent' and source_url in json.dumps(r.response) for r in responses))
                text = f'Sales: General care guidance: {source_url}. Our jacket\'s care label is still unknown.\nDecision: DEFER'
            else:
                self.assertNotIn('google_search_agent', llm_request.tools_dict)
                text = 'Customer: I will check the item-specific label first.\nDecision: DEFER'
            yield LlmResponse(content=types.Content(role='model', parts=[types.Part(text=text)]))

        events = []
        with patch.object(Gemini, 'generate_content_async', fake_generate), patch.object(LiteLlm, 'generate_content_async', fake_generate):
            async for event in runner.run_async(
                user_id='test', session_id=session.id,
                new_message=types.Content(role='user', parts=[types.Part(text='Look up general wool jacket care.')]),
            ):
                events.append(event)
        self.assertEqual(len(calls), 6)
        grounded = [e for e in events if e.author == 'sales_agent' and e.grounding_metadata]
        self.assertTrue(grounded, 'Google Search source metadata was not forwarded')
        self.assertTrue(any(chunk.web and chunk.web.uri == source_url
                            for e in grounded for chunk in e.grounding_metadata.grounding_chunks or []))

    async def test_search_failure_returns_unavailable_without_fabricated_sources(self):
        with patch.object(GoogleSearchAgentTool, 'run_async', new=AsyncMock(side_effect=RuntimeError('simulated outage'))):
            with self.assertLogs('my_agent.internet_tools', level='WARNING'):
                result = await internet_search_tool.run_async(
                    args={'request': 'General wool care'}, tool_context=SimpleNamespace(),
                )
        self.assertEqual(result['status'], 'unavailable')
        self.assertNotIn('sources', result)

    async def test_provider_quota_error_is_visible_to_sales(self):
        error = RuntimeError('Mock provider rejection')
        error.code = 429
        with patch.object(GoogleSearchAgentTool, 'run_async', new=AsyncMock(side_effect=error)):
            with self.assertLogs('my_agent.internet_tools', level='WARNING'):
                result = await internet_search_tool.run_async(
                    args={'request': 'Current manufacturer price'}, tool_context=SimpleNamespace(),
                )
        self.assertEqual(result['provider_status_code'], 429)
        self.assertEqual(result['status'], 'unavailable')
