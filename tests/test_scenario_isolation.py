import json
from types import SimpleNamespace
import unittest

from google.genai import types

from my_agent.agent import isolate_coordinator_request, reset_conversation


class ScenarioIsolationTest(unittest.TestCase):
    def context(self, message):
        return SimpleNamespace(
            user_content=types.Content(role='user', parts=[types.Part(text=message)]),
            state={
                'conversation_brief': {'old_requirements': ['OLD_WARRANTY_REQUIREMENT']},
                'public_dialogue': [{'speaker': 'customer_agent', 'text': 'OLD_FITTING_REQUEST'}],
            },
        )

    def test_fresh_scenario_excludes_old_requirements_and_history(self):
        context = self.context('Sell running shoes P006.')
        reset_conversation(context)
        request = SimpleNamespace(contents=[types.Content(role='user', parts=[
            types.Part(text='OLD_WARRANTY_REQUIREMENT OLD_FITTING_REQUEST')
        ])])
        isolate_coordinator_request(context, request)
        texts = '\n'.join(p.text or '' for c in request.contents for p in c.parts or [])
        self.assertEqual(texts, 'Sell running shoes P006.')
        self.assertEqual(context.state['public_dialogue'], [])

    def test_explicit_continuation_preserves_previous_context(self):
        context = self.context('Continue the previous conversation.')
        reset_conversation(context)
        request = SimpleNamespace(contents=[])
        isolate_coordinator_request(context, request)
        texts = '\n'.join(p.text or '' for c in request.contents for p in c.parts or [])
        self.assertIn('OLD_WARRANTY_REQUIREMENT', texts)
        self.assertIn('OLD_FITTING_REQUEST', texts)
        self.assertIn('Continue the previous conversation.', texts)
