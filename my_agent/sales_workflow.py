"""Catalog-first preparation for an internet-connected sales conversation."""

import logging
import re

from .product_tools import get_product_details, search_products
from .tool_activity import preparation_lookup, preparation_search

logger = logging.getLogger(__name__)


async def _prepare_external_product(context, internet_search_tool, brief, catalog_status):
    request = brief.get('product_request') or {}
    name = request.get('name', '').strip()
    if not name:
        # Compatibility with scenarios created before product_request was added.
        facts = brief.get('product_facts', [])
        if facts:
            name = re.sub(r'^Product(?:/Service)?\s*:\s*', '', facts[0], flags=re.I).strip()
    if not name:
        return False
    market = request.get('market') or 'unspecified'
    variant = request.get('variant') or 'unspecified'
    currency = request.get('currency') or 'unspecified'
    query = (
        f'{name}; variant: {variant}; market: {market}; currency: {currency}. '
        'Find official current manufacturer product information and purchase '
        'prices, or model lineup and starting prices for a broad brand request. '
        'Cite source URLs and identify market, currency, model, and price terms. '
        'Distinguish actual purchase price from monthly lease/finance payments, '
        'savings, and tax incentives. If market is unspecified, label any '
        'market-specific examples; never silently assume a local price.'
    )
    cache = dict(context.state.get('sales_research_cache', {}))
    cache_key = f'external:{name.casefold()}:{market.casefold()}:{variant.casefold()}:{currency.casefold()}'
    if cache_key not in cache:
        logger.info('Researching external product and current prices: %s', name)
        result = await preparation_search(context, internet_search_tool, query)
        cache[cache_key] = {'query': query, 'result': result}
        context.state['sales_research_cache'] = cache
    research = cache[cache_key]
    failed = isinstance(research['result'], dict) and research['result'].get('status') == 'unavailable'
    context.state['sales_preparation'] = {
        'status': 'research_unavailable' if failed else 'external_product_researched',
        'source_type': 'external',
        'requested_product': {'name': name, 'market': market, 'variant': variant, 'currency': currency},
        'local_catalog_status': catalog_status,
        'internet_research': research,
        'pricing_authority': 'Public reference prices only; no local discount or order authority.',
        'next_step': (
            'Disclose that live external product information or prices could not be checked. Do not invent them.'
            if failed else
            'Pitch the requested product using sourced facts. State researched prices with market, currency, variant, and conditions; label starting prices. If scope is ambiguous, explain the researched options and ask a focused clarifying question. Do not redirect to clothing.'
        ),
    }
    return True


def _mentioned_products(text, products):
    normalized = ' '.join(re.findall(r'\w+', text.casefold().replace('woolen', 'wool')))
    exact = [p for p in products if (
        re.search(r'\b' + re.escape(p['product_id'].casefold()) + r'\b', normalized)
        or re.search(r'\b' + re.escape(' '.join(re.findall(r'\w+', p['product_name'].casefold()))) + r'\b', normalized)
    )]
    if exact:
        return exact
    return [p for p in products if re.search(r'\b' + re.escape(p['category'].casefold()) + r'\b', normalized)]


async def prepare_sales_research(context, internet_search_tool):
    """Research the requested product, whether locally cataloged or externally listed."""
    catalog = preparation_lookup(context, 'search_products', search_products, '')
    products = catalog.get('products', [])
    brief = context.state.get('conversation_brief', {})
    customer_text = next((turn['text'] for turn in reversed(context.state.get('public_dialogue', []))
                          if turn['speaker'] == 'customer_agent'), '')
    candidates = _mentioned_products(customer_text, products)
    if not candidates:
        target = (brief.get('product_request') or {}).get('name') or ' '.join(brief.get('product_facts', []))
        candidates = _mentioned_products(target, products)
    if not candidates and await _prepare_external_product(context, internet_search_tool, brief, catalog['status']):
        return
    if len(candidates) != 1:
        context.state['sales_preparation'] = {
            'status': 'select_product' if catalog['status'] == 'ok' else 'catalog_unavailable',
            'candidates': candidates or products,
            'message': 'Clarify the product choice. Do not select an arbitrary item or invent details.',
        }
        return
    product_id = candidates[0]['product_id']
    details = preparation_lookup(context, 'get_product_details', get_product_details, product_id)
    if details['status'] != 'ok':
        context.state['sales_preparation'] = {'status': 'catalog_unavailable', 'catalog_result': details}
        return
    product = details['product']
    cache = dict(context.state.get('sales_research_cache', {}))
    if product_id not in cache:
        query = f"{product['product_name']} buying guide benefits limitations reliable sources"
        logger.info('Preparing internet-backed sales pitch for %s', product_id)
        result = await preparation_search(context, internet_search_tool, query)
        cache[product_id] = {'query': query, 'result': result}
        context.state['sales_research_cache'] = cache
    research = cache[product_id]
    failed = isinstance(research['result'], dict) and research['result'].get('status') == 'unavailable'
    context.state['sales_preparation'] = {
        'status': 'research_unavailable' if failed else 'prepared',
        'source_type': 'catalog',
        'catalog': details,
        'internet_research': research,
        'next_step': (
            'Explain the catalog-backed offer. Disclose unavailable research; do not invent evidence.'
            if failed else
            'Use supported research to explain relevant value with source links, ask about needs, handle objections, and seek a purchase when fit and price are acceptable.'
        ),
    }
