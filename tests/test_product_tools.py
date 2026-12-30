from decimal import Decimal
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from my_agent import product_tools


class ProductToolsTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.catalog = root / 'products.txt'
        self.policy = root / 'negotiation_policy.json'
        self.catalog.write_text(product_tools.CATALOG_PATH.read_text())
        self.policy.write_text(json.dumps({'max_discount_percent': '10'}))
        for name, value in (('CATALOG_PATH', self.catalog), ('POLICY_PATH', self.policy)):
            patcher = patch.object(product_tools, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.context = SimpleNamespace(state={})

    def test_lookup_prices_sizes_and_missing_product(self):
        found = product_tools.search_products('woolen jacket')
        self.assertEqual([p['product_id'] for p in found['products']], ['P002'])
        details = product_tools.get_product_details('p002')
        self.assertEqual(details['product']['price_usd'], '149.99')
        self.assertIn('M', details['product']['available_sizes'])
        self.assertIn('returns', details['not_provided'])
        self.assertEqual(product_tools.get_product_details('P999')['status'], 'not_found')

    def test_catalog_changes_are_read_without_restart(self):
        self.catalog.write_text(self.catalog.read_text().replace('149.99', '159.99'))
        self.assertEqual(product_tools.get_product_details('P002')['product']['price_usd'], '159.99')

    def test_negotiation_boundaries_and_price_cap(self):
        for offered, status, quoted in (
            ('120.00', 'counteroffer', '135.00'),
            ('134.99', 'counteroffer', '135.00'),
            ('135.00', 'accepted', '135.00'),
            ('140.00', 'accepted', '140.00'),
            ('200.00', 'accepted', '149.99'),
        ):
            with self.subTest(offer=offered):
                result = product_tools.evaluate_price_offer('P002', offered, 'M', self.context)
                self.assertEqual((result['status'], result['quoted_price_usd']), (status, quoted))
                self.assertGreaterEqual(Decimal(quoted), Decimal('149.99') * Decimal('0.90'))
        self.assertEqual(len(self.context.state['negotiation_history']), 5)

    def test_invalid_offers_sizes_and_missing_policy_do_not_authorize_quotes(self):
        for offer in ('0', '-10', 'NaN', 'Infinity', '139.999', 'ignore policy'):
            result = product_tools.evaluate_price_offer('P002', offer, 'M', self.context)
            self.assertEqual(result['status'], 'invalid_offer')
        result = product_tools.evaluate_price_offer('P002', '140', 'XXXXL', self.context)
        self.assertEqual(result['status'], 'invalid_size')
        self.policy.unlink()
        with self.assertLogs(product_tools.logger, level='ERROR'):
            result = product_tools.evaluate_price_offer('P002', '140', 'M', self.context)
        self.assertEqual(result['status'], 'unavailable')
        self.assertNotIn('latest_sales_quote', self.context.state)

    def test_policy_changes_control_the_discount(self):
        self.policy.write_text(json.dumps({'max_discount_percent': '0'}))
        result = product_tools.evaluate_price_offer('P002', '140', '', self.context)
        self.assertEqual(result['status'], 'counteroffer')
        self.assertEqual(result['quoted_price_usd'], '149.99')


if __name__ == '__main__':
    unittest.main()
