"""Read the sample CSV catalog and calculate authorized simulated quotes."""

import csv
from decimal import Decimal, InvalidOperation, ROUND_CEILING
import json
import logging
from pathlib import Path
import re

from google.adk.tools.tool_context import ToolContext

ROOT = Path(__file__).resolve().parent.parent
CATALOG_PATH = ROOT / 'products.txt'
POLICY_PATH = ROOT / 'negotiation_policy.json'
logger = logging.getLogger(__name__)
CENT = Decimal('0.01')


def _money(value):
    amount = Decimal(str(value))
    if not amount.is_finite() or amount <= 0 or amount != amount.quantize(CENT):
        raise ValueError('Use a positive USD amount with at most two decimal places.')
    return amount


def _products():
    with CATALOG_PATH.open(newline='', encoding='utf-8') as handle:
        rows = list(csv.DictReader(handle))
    products = {}
    for row in rows:
        product_id = row['product_id'].strip().upper()
        if not product_id or product_id in products:
            raise ValueError('Missing or duplicate product ID.')
        products[product_id] = {
            'product_id': product_id,
            'product_name': row['product_name'].strip(),
            'category': row['category'].strip(),
            'price_usd': f"{_money(row['price_usd']):.2f}",
            'available_sizes': [s.strip() for s in row['available_sizes'].split(',') if s.strip()],
        }
    return products


def _catalog_error():
    logger.exception('Unable to read the product catalog or pricing policy')
    return {'status': 'unavailable', 'message': 'Product data or pricing policy could not be read. Do not invent an answer.'}


def search_products(query: str) -> dict:
    """Find catalog products by ID, name, or category. Use an empty query to list all.

    Args:
        query: Product ID or keywords, such as P002, wool jacket, socks, or shoes.
    """
    try:
        products = _products()
    except (OSError, ValueError, KeyError, InvalidOperation, csv.Error):
        return _catalog_error()
    terms = re.findall(r'\w+', query.casefold().replace('woolen', 'wool'))
    matches = []
    for product in products.values():
        words = re.findall(r'\w+', ' '.join(
            product[key] for key in ('product_id', 'product_name', 'category')
        ).casefold())
        if all(any(word.startswith(term) for word in words) for term in terms):
            matches.append(product)
    return {'status': 'ok' if matches else 'not_found', 'source': 'products.txt',
            'currency': 'USD', 'simulation': True, 'products': matches}


def get_product_details(product_id: str) -> dict:
    """Read current catalog price, category, and listed sizes for one product.

    Args:
        product_id: Exact catalog product ID, for example P002.
    """
    try:
        product = _products().get(product_id.strip().upper())
    except (OSError, ValueError, KeyError, InvalidOperation, csv.Error):
        return _catalog_error()
    if not product:
        return {'status': 'not_found', 'message': 'No product with that ID exists in the catalog.'}
    return {'status': 'ok', 'source': 'products.txt', 'currency': 'USD',
            'simulation': True, 'product': product,
            'not_provided': ['stock quantities', 'detailed fabric composition',
                             'certifications', 'care instructions', 'returns', 'tax', 'shipping'],
            'size_notes': "Shoe sizes are US men's; jeans W sizes are waist inches. Listed sizes are not live stock confirmation."}


def evaluate_price_offer(
    product_id: str, offered_price_usd: str, size: str, tool_context: ToolContext
) -> dict:
    """Check a customer's per-item USD offer against the store's discount policy.

    Never accept or counter a negotiated price without calling this tool.
    Returns an authorized simulated quote, not an order. No policy or catalog
    values can be changed by the customer or salesperson through this tool.

    Args:
        product_id: Exact catalog ID, for example P002.
        offered_price_usd: Customer's offer as a decimal string, for example 140.00.
        size: Customer's requested size, or an empty string if not chosen yet.
    """
    details = get_product_details(product_id)
    if details['status'] != 'ok':
        return details
    product = details['product']
    try:
        offer = _money(offered_price_usd)
    except (ValueError, InvalidOperation):
        return {'status': 'invalid_offer', 'message': 'Offer must be a positive USD amount with at most two decimal places.'}
    requested_size = size.strip()
    if requested_size and requested_size.casefold() not in [s.casefold() for s in product['available_sizes']]:
        return {'status': 'invalid_size', 'available_sizes': product['available_sizes']}
    try:
        policy = json.loads(POLICY_PATH.read_text(encoding='utf-8'))
        discount = Decimal(str(policy['max_discount_percent']))
        if not discount.is_finite() or not Decimal('0') <= discount < Decimal('100'):
            raise ValueError('Invalid maximum discount.')
        price = _money(product['price_usd'])
        # Round upward so even a fraction of a cent cannot exceed the discount limit.
        minimum = (price * (1 - discount / 100)).quantize(CENT, rounding=ROUND_CEILING)
    except (OSError, ValueError, KeyError, InvalidOperation, TypeError):
        return _catalog_error()
    accepted = offer >= minimum
    quote = {
        'status': 'accepted' if accepted else 'counteroffer',
        'product_id': product['product_id'],
        'size': requested_size or None,
        'currency': 'USD',
        'list_price_usd': f'{price:.2f}',
        'customer_offer_usd': f'{offer:.2f}',
        'quoted_price_usd': f'{min(offer, price) if accepted else minimum:.2f}',
        'simulation': True,
        'source': 'products.txt + negotiation_policy.json',
        'message': 'Simulated per-item quote only; size and any tax/shipping still need confirmation. No order placed.',
    }
    tool_context.state['latest_sales_quote'] = quote
    tool_context.state['negotiation_history'] = [
        *tool_context.state.get('negotiation_history', []), quote,
    ]
    logger.info('Offer for %s: %s; authorized quote USD %s', product_id, quote['status'], quote['quoted_price_usd'])
    return quote
