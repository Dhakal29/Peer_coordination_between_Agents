from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock

from my_agent.sales_workflow import prepare_sales_research


class SalesWorkflowTest(unittest.IsolatedAsyncioTestCase):
    def context(self, product):
        return SimpleNamespace(state={
            'conversation_brief': {
                'product_facts': [product],
                'customer_profile': {'budget': 'PRIVATE_BUDGET_MARKER'},
            },
            'public_dialogue': [],
        })

    async def test_external_tesla_request_searches_prices_instead_of_offering_clothing(self):
        context = self.context('Tesla Model 3')
        context.state['conversation_brief']['product_request'] = {
            'name': 'Tesla Model 3', 'market': 'US', 'variant': 'specified test variant', 'currency': 'USD',
        }
        tool = SimpleNamespace(run_async=AsyncMock(return_value='Mock official product and purchase price with source.'))
        await prepare_sales_research(context, tool)
        preparation = context.state['sales_preparation']
        self.assertEqual(preparation['status'], 'external_product_researched')
        self.assertEqual(preparation['source_type'], 'external')
        self.assertNotIn('candidates', preparation)
        self.assertNotIn('catalog', preparation)
        query = tool.run_async.call_args.kwargs['args']['request']
        for term in ('Tesla Model 3', 'US', 'USD', 'purchase', 'prices', 'lease'):
            self.assertIn(term, query)
        self.assertNotIn('PRIVATE_BUDGET_MARKER', query)

    async def test_broad_external_brand_still_searches_with_unspecified_market(self):
        context = self.context('Tesla')
        tool = SimpleNamespace(run_async=AsyncMock(return_value='Mock model lineup with market-labeled starting prices.'))
        await prepare_sales_research(context, tool)
        self.assertEqual(context.state['sales_preparation']['status'], 'external_product_researched')
        self.assertIn('market: unspecified', tool.run_async.call_args.kwargs['args']['request'])
        self.assertIn('model lineup', tool.run_async.call_args.kwargs['args']['request'])

    async def test_external_cache_keeps_market_prices_separate(self):
        context = self.context('Tesla')
        context.state['conversation_brief']['product_request'] = {'name': 'Tesla', 'market': 'US'}
        tool = SimpleNamespace(run_async=AsyncMock(return_value='Mock external research.'))
        await prepare_sales_research(context, tool)
        await prepare_sales_research(context, tool)
        self.assertEqual(tool.run_async.await_count, 1)
        context.state['conversation_brief']['product_request']['market'] = 'UK'
        await prepare_sales_research(context, tool)
        self.assertEqual(tool.run_async.await_count, 2)

    async def test_external_search_failure_has_no_manufactured_price(self):
        context = self.context('Tesla')
        tool = SimpleNamespace(run_async=AsyncMock(return_value={'status': 'unavailable'}))
        await prepare_sales_research(context, tool)
        self.assertEqual(context.state['sales_preparation']['status'], 'research_unavailable')
        self.assertNotIn('price', context.state['sales_preparation'])

    async def test_automatically_reads_catalog_and_researches_once_per_product(self):
        context = self.context('Wool Jacket P002')
        tool = SimpleNamespace(run_async=AsyncMock(return_value='Public background with source links.'))
        await prepare_sales_research(context, tool)
        preparation = context.state['sales_preparation']
        self.assertEqual(preparation['status'], 'prepared')
        self.assertEqual(preparation['catalog']['product']['price_usd'], '149.99')
        self.assertEqual(preparation['internet_research']['result'], 'Public background with source links.')
        self.assertNotIn('PRIVATE_BUDGET_MARKER', str(tool.run_async.call_args.kwargs['args']))
        await prepare_sales_research(context, tool)
        self.assertEqual(tool.run_async.await_count, 1)
        context.state['public_dialogue'] = [{'speaker': 'customer_agent', 'text': 'What about Rain Jacket P003 instead?'}]
        await prepare_sales_research(context, tool)
        self.assertEqual(tool.run_async.await_count, 2)
        self.assertEqual(context.state['sales_preparation']['catalog']['product']['product_id'], 'P003')

    async def test_ambiguous_product_requires_selection_before_research(self):
        context = self.context('jacket')
        tool = SimpleNamespace(run_async=AsyncMock())
        await prepare_sales_research(context, tool)
        self.assertEqual(context.state['sales_preparation']['status'], 'select_product')
        self.assertEqual(len(context.state['sales_preparation']['candidates']), 2)
        tool.run_async.assert_not_awaited()

    async def test_failed_research_preserves_catalog_offer(self):
        context = self.context('P002')
        tool = SimpleNamespace(run_async=AsyncMock(return_value={'status': 'unavailable'}))
        await prepare_sales_research(context, tool)
        self.assertEqual(context.state['sales_preparation']['status'], 'research_unavailable')
        self.assertEqual(context.state['sales_preparation']['catalog']['product']['price_usd'], '149.99')

    async def test_hyphenated_product_name_can_be_identified(self):
        context = self.context('Cotton T-Shirt')
        tool = SimpleNamespace(run_async=AsyncMock(return_value='Public background.'))
        await prepare_sales_research(context, tool)
        self.assertEqual(context.state['sales_preparation']['catalog']['product']['product_id'], 'P001')
