# Project_with_Google_ADK

Enter a command for `coordinator_agent`, which creates a conversation brief.
Then two peer agents hold the conversation automatically: `customer_agent`
responds to pitches and raises concerns, and `sales_agent` leads with a pitch,
handles objections, and explicitly asks for the purchase. ADK displays the coordinator brief and each peer's reply as
separate events, prefixed `Coordinator:`, `Customer:`, and `Sales:`.

The root sequence runs the coordinator once, then alternates sales and customer
without a round limit. Either peer can propose BUY, DEFER, or DECLINE by ending
its reply with `Decision: BUY`, `Decision: DEFER`, or `Decision: DECLINE` on a
line by itself. The loop stops only when both latest replies have the same
explicit decision. This check runs after either agent, so a sales acknowledgement
ends the loop immediately. Mutual short farewell replies (such as `Goodbye!`)
also end the conversation with outcome `GOODBYE`. Questions or discussions about
goodbyes do not count as farewells. Other missing or conflicting decisions keep
the conversation going.
Each peer explains its decision before the marker; all replies remain visible.
Shared state stores the brief, latest replies, completion status, and outcome.
New inputs reset the agreement state. If agreement is never reached, the loop
continues until cancelled or interrupted by an API or runtime error.

Run `adk web` from this directory, select `my_agent`, and enter a scenario such as:

> Have the customer and sales agent discuss a laptop for programming with an $800 budget.
> Use hypothetical products and prices. Prioritize battery life and portability.

All three agents use the existing `gemini-2.5-flash` configuration. Each model call
logs its elapsed time, including retries. Six total attempts are allowed
per model call, so overloaded requests can still take several minutes.

The conversation is a simulation; no orders or payments are made. Workflow
behavior was verified using simulated model responses, without live API calls.

For health products, marketing claims are not treated as medical evidence.
The agents must not promise Viagra-equivalent effects or a 2-3 week onset for
Yarsagumba. Background on cordyceps and evidence limitations:
https://www.mskcc.org/cancer-care/integrative-medicine/herbs/cordyceps

Run the offline coordination test with `python -m unittest discover -s tests -v`.
This verifies sequencing, agreement-based stopping, disagreement, shared history,
and reset on new input;
it does not validate the persuasiveness or medical accuracy of live model output.

The coordinator gives the customer a consistent motivation, budget, urgency,
trust level, and purchase requirements. The default buyer is cautious and has
no urgency. The customer follows up on unresolved objections, distinguishes
claims from evidence, and can defer or decline. Supply a specific persona in
your input to customize these traits. These instructions guide model behavior;
they do not guarantee realism or a particular outcome.
