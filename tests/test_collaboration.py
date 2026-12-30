import unittest
from unittest.mock import patch

from google.adk.models.google_llm import Gemini
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import InMemoryRunner
from google.genai import types

from my_agent.agent import is_farewell, root_agent


class CollaborationTest(unittest.IsolatedAsyncioTestCase):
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
                replies = ['Coordinator: Discuss a jacket.'] + dialogue
                calls = []

                async def fake_generate(model, llm_request, stream=False):
                    self.assertLess(len(calls), len(replies), 'Loop continued after agreement')
                    reply = replies[len(calls)]
                    calls.append(reply)
                    yield LlmResponse(content=types.Content(
                        role='model', parts=[types.Part(text=reply)]
                    ))

                visible = []
                with patch.object(Gemini, 'generate_content_async', fake_generate):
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
            replies = [f'Coordinator: Discuss a {scenario}.'] + [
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
                    self.assertFalse((await runner.session_service.get_session(app_name='my_agent', user_id='test', session_id=session.id)).state['conversation_complete'])
                else:
                    self.assertIn(replies[0], instructions)
                    self.assertIn(replies[index - 1], history)
                requests.append(llm_request)
                yield LlmResponse(content=types.Content(
                    role='model', parts=[types.Part(text=replies[index])]
                ))

            visible = []
            with patch.object(Gemini, 'generate_content_async', fake_generate):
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
            self.assertEqual(saved.state['conversation_brief'], replies[0])
            self.assertEqual(saved.state['customer_message'], replies[-1])
            self.assertEqual(saved.state['sales_message'], replies[-2])
            self.assertTrue(saved.state['conversation_complete'])
            self.assertEqual(saved.state['conversation_outcome'], decision)


if __name__ == '__main__':
    unittest.main()
