from types import SimpleNamespace
import unittest

from my_agent.customer_tools import record_customer_assessment


class CustomerAssessmentTest(unittest.TestCase):
    def setUp(self):
        self.context = SimpleNamespace(state={'conversation_brief': {
            'customer_profile': {
                'purchase_requirements': ['Size M', 'Price within budget'],
                'preferences': ['Gift wrapping'],
            },
        }})

    def record(self, met, unmet, unknown, decision):
        return record_customer_assessment(
            'P002', met, unmet, unknown, decision,
            'Assessment of the quoted offer.', self.context,
        )

    def test_can_record_buy_when_essentials_met_without_optional_preference(self):
        result = self.record(['Size M', 'Price within budget'], [], [], 'BUY')
        self.assertEqual(result['status'], 'recorded')
        self.assertEqual(self.context.state['customer_assessment']['decision'], 'BUY')

    def test_unresolved_essentials_cannot_be_recorded_as_buy(self):
        result = self.record(['Size M'], [], ['Price within budget'], 'BUY')
        self.assertEqual(result['status'], 'unresolved')
        self.assertNotIn('customer_assessment', self.context.state)

    def test_buyer_can_defer_decline_or_continue_without_forced_purchase(self):
        for choice in ('CONTINUE', 'DEFER', 'DECLINE'):
            self.assertEqual(self.record(['Size M'], ['Price within budget'], [], choice)['status'], 'recorded')

    def test_missing_duplicate_or_invented_essential_classifications_rejected(self):
        for met, unmet, unknown in (
            (['Size M'], [], []),
            (['Size M', 'Price within budget'], ['Size M'], []),
            (['Size M', 'Price within budget', 'Unrequested guarantee'], [], []),
        ):
            self.assertEqual(self.record(met, unmet, unknown, 'BUY')['status'], 'incomplete')
