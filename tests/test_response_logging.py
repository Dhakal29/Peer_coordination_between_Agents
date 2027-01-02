import unittest
from unittest.mock import patch

from google.adk.models.google_llm import Gemini
from google.adk.models.lite_llm import LiteLlm
from google.adk.models.llm_response import LlmResponse
from google.genai import types

from my_agent.agent import TimedGemini, TimedOpenAI
from my_agent.response_logging import log_llm_response


class ResponseLoggingTest(unittest.IsolatedAsyncioTestCase):
    async def test_both_wrappers_log_output_and_preserve_response(self):
        for base, model in (
            (Gemini, TimedGemini(model='gemini-2.5-flash')),
            (LiteLlm, TimedOpenAI(model='openai/gpt-6.2-sol')),
        ):
            with self.subTest(model=model.model):
                response = LlmResponse(content=types.Content(role='model', parts=[
                    types.Part(text='Sales: The jacket is $149.99.'),
                ]))

                async def fake_generate(self, llm_request, stream=False):
                    yield response

                with patch.object(base, 'generate_content_async', fake_generate):
                    with self.assertLogs('my_agent.response_logging', level='INFO') as logs:
                        results = [item async for item in model.generate_content_async(None)]
                self.assertIs(results[0], response)
                self.assertIn(model.model, logs.output[0])
                self.assertIn('Sales: The jacket is $149.99.', logs.output[0])

    def test_internal_parts_and_tool_arguments_are_not_logged(self):
        response = LlmResponse(content=types.Content(role='model', parts=[
            types.Part(text='OMITTED_INTERNAL_PART', thought=True),
            types.Part(text='Customer: What sizes are listed?'),
            types.Part(function_call=types.FunctionCall(
                name='get_product_details', args={'product_id': 'PRIVATE_ARGUMENT_MARKER'},
            )),
        ]))
        with self.assertLogs('my_agent.response_logging', level='INFO') as logs:
            log_llm_response('test-model', response)
        output = '\n'.join(logs.output)
        self.assertIn('Customer: What sizes are listed?', output)
        self.assertIn('get_product_details', output)
        self.assertNotIn('OMITTED_INTERNAL_PART', output)
        self.assertNotIn('PRIVATE_ARGUMENT_MARKER', output)

    def test_streaming_final_output_is_logged_without_duplicate_fragments(self):
        content = types.Content(role='model', parts=[types.Part(text='Visible answer')])
        with self.assertLogs('my_agent.response_logging', level='INFO') as logs:
            log_llm_response('test-model', LlmResponse(content=content, partial=True))
            log_llm_response('test-model', LlmResponse(content=content, partial=False))
        self.assertEqual(len(logs.output), 1)
