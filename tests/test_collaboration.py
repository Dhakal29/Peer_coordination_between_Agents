import json
import unittest
from unittest.mock import AsyncMock, patch

from google.adk.models.google_llm import Gemini
from google.adk.models.lite_llm import LiteLlm
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import InMemoryRunner
from google.adk.agents.run_config import RunConfig
from google.genai import types

from my_agent.agent import customer_agent, sales_agent, coordinator_agent, is_farewell, root_agent


def scenario_brief(product):
    return json.dumps({
        'product_facts': [f'Product: {product}'],
        'unknowns': ['Materials and returns not supplied'],
        'customer_profile': {
            'situation': 'PRIVATE_BUYER_CONTEXT',
            'budget': 'unknown',
            'urgency': 'none',
            'trust_level': 'low',
            'purchase_requirements': ['Evidence of quality'],
            'preferences': [],
        },
        'sales_objective': 'PRIVATE_SELLER_OBJECTIVE',
    })


class CollaborationTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        # These tests exercise peer orchestration; web research is tested separately.
        search = patch('my_agent.agent.internet_search_tool.run_async', new=AsyncMock(
            return_value='Offline generic product guidance.'
        ))
        search.start()
        self.addCleanup(search.stop)
        filesystem = patch('my_agent.agent.filesystem_toolset.get_tools', new=AsyncMock(return_value=[]))
        filesystem.start()
        self.addCleanup(filesystem.stop)

    async def test_customer_can_record_private_assessment_and_choose_buy(self):
        runner = InMemoryRunner(agent=root_agent, app_name='my_agent')
        self.addAsyncCleanup(runner.close)
        session = await runner.session_service.create_session(app_name='my_agent', user_id='test')
        calls = []

        async def fake_generate(model, llm_request, stream=False):
            index = len(calls)
            self.assertLess(index, 5)
            calls.append(index)
            if index == 0:
                brief = json.loads(scenario_brief('P002 jacket'))
                brief['customer_profile']['purchase_requirements'] = ['Size M']
                brief['customer_profile']['preferences'] = ['Gift wrapping']
                text = json.dumps(brief)
            elif index == 1:
                self.assertEqual(set(llm_request.tools_dict), {
                    'search_products', 'get_product_details', 'evaluate_price_offer', 'google_search_agent',
                })
                text = 'Sales: Size M is listed for this jacket.'
            elif index == 2:
                self.assertEqual(set(llm_request.tools_dict), {'record_customer_assessment'})
                yield LlmResponse(content=types.Content(role='model', parts=[types.Part(
                    function_call=types.FunctionCall(name='record_customer_assessment', args={
                        'product_id': 'P002', 'met_requirements': ['Size M'],
                        'unmet_requirements': [], 'unknown_requirements': [],
                        'decision': 'BUY', 'reason': 'The required size is listed.',
                    })
                )]))
                return
            elif index == 3:
                responses = [p.function_response for c in llm_request.contents for p in c.parts or [] if p.function_response]
                self.assertEqual(responses[-1].response['status'], 'recorded')
                text = 'Customer: That meets my size requirement.\nDecision: BUY'
            else:
                self.assertNotIn('your_assessment', str(llm_request.config.system_instruction))
                self.assertFalse(any(p.function_response and p.function_response.name == 'record_customer_assessment'
                                     for c in llm_request.contents for p in c.parts or []))
                text = 'Sales: Agreed.\nDecision: BUY'
            yield LlmResponse(content=types.Content(role='model', parts=[types.Part(text=text)]))

        with patch.object(Gemini, 'generate_content_async', fake_generate), patch.object(LiteLlm, 'generate_content_async', fake_generate):
            async for _ in runner.run_async(
                user_id='test', session_id=session.id,
                new_message=types.Content(role='user', parts=[types.Part(text='Discuss a jacket.')]),
            ):
                pass
        saved = await runner.session_service.get_session(app_name='my_agent', user_id='test', session_id=session.id)
        self.assertEqual(saved.state['customer_assessment']['decision'], 'BUY')
        self.assertEqual(saved.state['conversation_outcome'], 'BUY')
        self.assertTrue(any(entry['agent'] == 'customer_agent'
                            and entry['tool'] == 'record_customer_assessment'
                            and entry['status'] == 'recorded'
                            for entry in saved.state['tool_activity']))

    async def test_more_than_151_messages_without_runtime_call_limit(self):
        runner = InMemoryRunner(agent=root_agent, app_name='my_agent')
        self.addAsyncCleanup(runner.close)
        session = await runner.session_service.create_session(app_name='my_agent', user_id='test')
        calls = []

        async def fake_generate(model, llm_request, stream=False):
            index = len(calls)
            self.assertLessEqual(index, 154, 'Did not stop at mutual agreement')
            calls.append(index)
            if index == 0:
                text = scenario_brief('jacket')
            else:
                speaker = 'Sales' if index % 2 else 'Customer'
                text = f'{speaker}: Public message {index}.'
                if index >= 153:
                    text += '\nDecision: BUY'
            yield LlmResponse(content=types.Content(role='model', parts=[types.Part(text=text)]))

        with patch.object(Gemini, 'generate_content_async', fake_generate), patch.object(LiteLlm, 'generate_content_async', fake_generate), patch('logging.Logger.warning'):
            async for _ in runner.run_async(
                user_id='test', session_id=session.id,
                new_message=types.Content(role='user', parts=[types.Part(text='Discuss a jacket.')]),
                run_config=RunConfig(max_llm_calls=0),
            ):
                pass
        self.assertEqual(len(calls), 155)
        saved = await runner.session_service.get_session(app_name='my_agent', user_id='test', session_id=session.id)
        self.assertEqual(len(saved.state['public_dialogue']), 154)
        self.assertTrue(saved.state['conversation_complete'])

    async def test_real_catalog_tools_and_negotiation_survive_context_filter(self):
        runner = InMemoryRunner(agent=root_agent, app_name='my_agent')
        self.addAsyncCleanup(runner.close)
        session = await runner.session_service.create_session(app_name='my_agent', user_id='test')
        calls = []
        results = {}

        async def fake_generate(model, llm_request, stream=False):
            index = len(calls)
            self.assertLess(index, 9, 'Conversation did not finish after agreement')
            calls.append(model.model)
            for content in llm_request.contents:
                for part in content.parts or []:
                    if part.function_response:
                        results[part.function_response.name] = part.function_response.response
            if index == 0:
                text = scenario_brief('P002 jacket')
            elif index == 1:
                yield LlmResponse(content=types.Content(role='model', parts=[types.Part(
                    function_call=types.FunctionCall(name='search_products', args={'query': 'jacket'})
                )]))
                return
            elif index == 2:
                self.assertEqual(results['search_products']['status'], 'ok')
                yield LlmResponse(content=types.Content(role='model', parts=[types.Part(
                    function_call=types.FunctionCall(name='get_product_details', args={'product_id': 'P002'})
                )]))
                return
            elif index == 3:
                self.assertEqual(results['get_product_details']['product']['price_usd'], '149.99')
                text = 'Sales: The Wool Jacket is $149.99 and size M is listed.'
            elif index == 4:
                self.assertNotIn('evaluate_price_offer', llm_request.tools_dict)
                text = 'Customer: Would you accept $120 for size M?'
            elif index == 5:
                yield LlmResponse(content=types.Content(role='model', parts=[types.Part(
                    function_call=types.FunctionCall(name='evaluate_price_offer', args={
                        'product_id': 'P002', 'offered_price_usd': '120.00', 'size': 'M',
                    })
                )]))
                return
            elif index == 6:
                self.assertEqual(results['evaluate_price_offer']['status'], 'counteroffer')
                self.assertEqual(results['evaluate_price_offer']['quoted_price_usd'], '135.00')
                text = 'Sales: I can offer $135.00 for size M, excluding unknown tax and shipping.'
            elif index == 7:
                self.assertNotIn('latest_quote', str(llm_request.config.system_instruction))
                text = 'Customer: I accept that simulated quote.\nDecision: BUY'
            else:
                text = 'Sales: Agreed on the simulated quote.\nDecision: BUY'
            yield LlmResponse(content=types.Content(role='model', parts=[types.Part(text=text)]))

        with patch.object(Gemini, 'generate_content_async', fake_generate), patch.object(LiteLlm, 'generate_content_async', fake_generate):
            async for _ in runner.run_async(
                user_id='test', session_id=session.id,
                new_message=types.Content(role='user', parts=[types.Part(text='Negotiate a jacket.')]),
            ):
                pass
        self.assertEqual(len(calls), 9)
        saved = await runner.session_service.get_session(app_name='my_agent', user_id='test', session_id=session.id)
        self.assertEqual(saved.state['latest_sales_quote']['quoted_price_usd'], '135.00')
        self.assertEqual(saved.state['conversation_outcome'], 'BUY')
        self.assertEqual(len(saved.state['public_dialogue']), 5)
        native_completed = {
            entry['tool'] for entry in saved.state['tool_activity']
            if entry['origin'] == 'agent' and entry['phase'] == 'completed'
        }
        self.assertTrue({'search_products', 'get_product_details', 'evaluate_price_offer'} <= native_completed)
        prepared = {
            entry['tool'] for entry in saved.state['tool_activity']
            if entry['origin'] == 'preparation' and entry['phase'] == 'completed'
        }
        self.assertTrue({'search_products', 'get_product_details', 'google_search_agent'} <= prepared)

    def test_customer_uses_openai_and_sales_uses_gemini(self):
        self.assertIsInstance(customer_agent.model, LiteLlm)
        self.assertEqual(customer_agent.model.model, 'openai/gpt-6.2-sol')
        self.assertIsInstance(sales_agent.model, Gemini)
        self.assertIsInstance(coordinator_agent.model, Gemini)

    async def test_stops_on_sales_agreement_or_mutual_goodbye(self):
        cases = [
            (['Sales: What matters to you?',
              'Customer: I will pass.\nDecision: DECLINE',
              'Sales: I respect your decision.\nDecision: DECLINE'], 'DECLINE'),
            (['Sales: Can I help?', 'Customer: Goodbye.',
              'Sales: Goodbye!'], 'GOODBYE'),
            (['Sales: Goodbye!', 'Customer: Thanks, goodbye for now.'], 'GOODBYE'),
        ]
        for dialogue, expected in cases:
            with self.subTest(expected=expected, dialogue=dialogue):
                runner = InMemoryRunner(agent=root_agent, app_name='my_agent')
                self.addAsyncCleanup(runner.close)
                session = await runner.session_service.create_session(
                    app_name='my_agent', user_id='test'
                )
                replies = [scenario_brief('jacket')] + dialogue
                calls = []

                async def fake_generate(model, llm_request, stream=False):
                    self.assertLess(len(calls), len(replies), 'Loop continued after agreement')
                    reply = replies[len(calls)]
                    calls.append(reply)
                    yield LlmResponse(content=types.Content(
                        role='model', parts=[types.Part(text=reply)]
                    ))

                visible = []
                with patch.object(Gemini, 'generate_content_async', fake_generate), patch.object(LiteLlm, 'generate_content_async', fake_generate):
                    async for event in runner.run_async(
                        user_id='test', session_id=session.id,
                        new_message=types.Content(role='user', parts=[types.Part(text='Sell a jacket.')]),
                    ):
                        if event.content:
                            text = ''.join(p.text or '' for p in event.content.parts or [])
                            if text:
                                visible.append(text)
                self.assertEqual(visible, replies)
                saved = await runner.session_service.get_session(
                    app_name='my_agent', user_id='test', session_id=session.id
                )
                self.assertTrue(saved.state['conversation_complete'])
                self.assertEqual(saved.state['conversation_outcome'], expected)

    def test_goodbye_questions_and_quotations_are_not_closings(self):
        for message in ('Customer: Should I say goodbye?',
                        'Sales: The customer said "goodbye" yesterday.',
                        'Customer: Goodbye, but what is the price?',
                        'Sales: Say goodbye to high prices!'):
            self.assertFalse(is_farewell(message), message)

    async def test_coordinator_briefs_peers_and_all_turns_are_visible(self):
        runner = InMemoryRunner(agent=root_agent, app_name='my_agent')
        self.addAsyncCleanup(runner.close)
        session = await runner.session_service.create_session(
            app_name='my_agent', user_id='test'
        )
        self.assertIsNone(root_agent.sub_agents[1].max_iterations)

        # Reuse the session to verify a new command replaces the previous brief.
        for scenario, exchanges, decision in (('laptop', 2, 'BUY'), ('phone', 4, 'DEFER')):
            expected_authors = ['coordinator_agent'] + ['sales_agent', 'customer_agent'] * exchanges
            replies = [scenario_brief(scenario)] + [
                f'{"Sales" if i % 2 == 0 else "Customer"}: {scenario} turn {i}'
                for i in range(exchanges * 2)
            ]
            # A proposed decision and a different customer decision must not stop.
            replies[1] += '\nDecision: BUY'
            replies[2] += '\nDecision: DECLINE'
            replies[-2] += f'\nDecision: {decision}'
            replies[-1] += f'\nDecision: {decision}'
            requests = []

            async def fake_generate(model, llm_request, stream=False):
                index = len(requests)
                instructions = str(llm_request.config.system_instruction)
                history = '\n'.join(
                    part.text or ''
                    for content in llm_request.contents
                    for part in (content.parts or [])
                )
                if index == 0:
                    self.assertIn(scenario, history)
                    self.assertNotIn('PRIVATE_BUYER_CONTEXT', history)
                    self.assertNotIn('PRIVATE_SELLER_OBJECTIVE', history)
                    if scenario == 'phone':
                        self.assertNotIn('laptop', history)
                    self.assertFalse((await runner.session_service.get_session(app_name='my_agent', user_id='test', session_id=session.id)).state['conversation_complete'])
                else:
                    self.assertIn(f'Product: {scenario}', instructions)
                    # Raw user commands and the coordinator brief are not history.
                    self.assertNotIn(replies[0], history)
                    self.assertNotIn(f'Have the agents discuss a {scenario}.', history)
                    if index > 1:
                        self.assertIn(json.dumps(replies[index - 1])[1:-1], instructions)
                    combined = instructions + history
                    if index % 2 == 0:  # customer
                        self.assertIn('PRIVATE_BUYER_CONTEXT', instructions)
                        self.assertNotIn('PRIVATE_SELLER_OBJECTIVE', combined)
                    else:  # sales
                        self.assertIn('PRIVATE_SELLER_OBJECTIVE', instructions)
                        self.assertNotIn('PRIVATE_BUYER_CONTEXT', combined)
                requests.append(llm_request)
                yield LlmResponse(content=types.Content(
                    role='model', parts=[types.Part(text=replies[index])]
                ))

            visible = []
            with patch.object(Gemini, 'generate_content_async', fake_generate), patch.object(LiteLlm, 'generate_content_async', fake_generate):
                async for event in runner.run_async(
                    user_id='test', session_id=session.id,
                    new_message=types.Content(role='user', parts=[
                        types.Part(text=f'Have the agents discuss a {scenario}.')
                    ]),
                ):
                    if event.content:
                        text = ''.join(part.text or '' for part in event.content.parts or [])
                        if text:
                            visible.append((event.author, text))

            self.assertEqual(visible, list(zip(expected_authors, replies)))
            self.assertEqual(len(requests), 1 + exchanges * 2)
            saved = await runner.session_service.get_session(
                app_name='my_agent', user_id='test', session_id=session.id
            )
            self.assertEqual(saved.state['conversation_brief'], json.loads(replies[0]))
            self.assertEqual([turn['text'] for turn in saved.state['public_dialogue']], replies[1:])
            self.assertEqual(saved.state['customer_message'], replies[-1])
            self.assertEqual(saved.state['sales_message'], replies[-2])
            self.assertTrue(saved.state['conversation_complete'])
            self.assertEqual(saved.state['conversation_outcome'], decision)


if __name__ == '__main__':
    unittest.main()
