"""Private bookkeeping for the buyer's own assessment of its requirements."""

from google.adk.tools.tool_context import ToolContext


def record_customer_assessment(
    product_id: str,
    met_requirements: list[str],
    unmet_requirements: list[str],
    unknown_requirements: list[str],
    decision: str,
    reason: str,
    tool_context: ToolContext,
) -> dict:
    """Record the buyer's independent assessment; never communicate it to sales.

    Args:
        product_id: Product being considered, or an empty string if not selected.
        met_requirements: Exact essential requirement names supported by the dialogue.
        unmet_requirements: Exact essential requirement names the product does not satisfy.
        unknown_requirements: Exact essential requirement names needing more information.
        decision: CONTINUE, BUY, DEFER, or DECLINE, chosen by the customer.
        reason: A short factual decision summary, not private reasoning.
    """
    brief = tool_context.state.get('conversation_brief', {})
    profile = brief.get('customer_profile', {})
    essential = profile.get('purchase_requirements', [])
    classified = met_requirements + unmet_requirements + unknown_requirements
    if len(classified) != len(set(classified)) or set(classified) != set(essential):
        return {
            'status': 'incomplete',
            'message': 'Classify every essential requirement exactly once using its exact name.',
            'essential_requirements': essential,
        }
    choice = decision.strip().upper()
    if choice not in {'CONTINUE', 'BUY', 'DEFER', 'DECLINE'} or not reason.strip():
        return {'status': 'invalid', 'message': 'Provide a valid decision and a short factual reason.'}
    if choice == 'BUY' and (unmet_requirements or unknown_requirements):
        return {
            'status': 'unresolved',
            'message': 'BUY cannot be recorded while your own essential requirements are unmet or unknown. Choose the next action yourself.',
        }
    assessment = {
        'product_id': product_id,
        'met_requirements': met_requirements,
        'unmet_requirements': unmet_requirements,
        'unknown_requirements': unknown_requirements,
        'decision': choice,
        'reason': reason.strip(),
    }
    tool_context.state['customer_assessment'] = assessment
    return {'status': 'recorded', 'assessment': assessment,
            'message': 'Private assessment saved. Reply to sales in your own words. No purchase occurred.'}
