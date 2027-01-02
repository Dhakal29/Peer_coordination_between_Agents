# Peer Collaboration Between Agents

A Google Agent Development Kit (ADK) application where a sales agent and a
customer agent hold a visible conversation about a product you specify.
A coordinator prepares their separate contexts; each peer generates its own
replies using a different model.

| Agent | Model | Responsibility |
| --- | --- | --- |
| Coordinator | Gemini `gemini-2.5-flash` | Extract product information and prepare the scenario |
| Sales | Gemini `gemini-2.5-flash` | Pitch the product, answer questions, and address objections |
| Customer | OpenAI `gpt-6.2-sol` through LiteLLM | Evaluate the offer independently and decide whether to buy |
| Internet research tool | Gemini `gemini-2.5-flash` with Google Search grounding | Automatically research an identified catalog product before pitching and answer follow-up research questions |

## 1. Check prerequisites

You need:

- Python **3.11 or newer** for the current dependencies.
- **Node.js 24 or newer**, with `npm` and `npx`, for the local filesystem MCP server.
- Git and internet access.
- A Gemini API key and access to the configured Gemini model.
- An OpenAI API key with access to `gpt-6.2-sol` and an available API billing balance.

Create keys in [Google AI Studio](https://aistudio.google.com/apikey) and the
[OpenAI API dashboard](https://platform.openai.com/api-keys). Each provider
bills its own requests. An API key authenticates access; it does not itself
provide credits. Check the billing organization/project associated with your key.

## 2. Get the project

```bash
git clone https://github.com/Dhakal29/Project_with_Google_ADK.git peer-collaboration-between-agents
cd peer-collaboration-between-agents
```

If you already have the repository locally, open that directory instead.

## 3. Create an isolated Python environment

On macOS or Linux, with Python 3.11 installed:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If you use `uv`, the equivalent setup is:

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt
source .venv/bin/activate
```

Use one setup method. Always run ADK from this environment so it can find the
same packages you installed. LiteLLM is the adapter between ADK Python and
OpenAI; requests still go to the OpenAI API using your key.

### Install the local filesystem MCP server

Check your Node.js tools, then install the pinned Node package:

```bash
node --version
npm --version
npx --version
npm ci --ignore-scripts
```

Python dependencies belong in `requirements.txt`, including `google-adk[mcp]`.
Node.js is a separately installed runtime; the Node server dependency belongs
in `package.json` and `package-lock.json`. The server is installed locally in
`node_modules`, which is ignored by Git.

ADK starts the server automatically over stdio when sales needs its tools.
You do not need to launch a second server or configure an HTTP port. It uses
the detected `npx` executable with `--offline --no-install`, so missing packages
produce a setup error instead of downloading software during a conversation.
Run `npm ci --ignore-scripts` first on each new checkout.

## 4. Configure API keys

Copy the placeholder configuration only when creating your first `.env` file:

```bash
cp -n my_agent/.env.example my_agent/.env
```

If `my_agent/.env` already exists, edit that file instead of replacing it.
Set these variables with your own values:

```dotenv
GOOGLE_GENAI_USE_VERTEXAI=FALSE
GOOGLE_API_KEY=replace_with_your_gemini_api_key
OPENAI_API_KEY=replace_with_your_openai_api_key
```

| Variable | Purpose |
| --- | --- |
| `GOOGLE_GENAI_USE_VERTEXAI` | `FALSE` selects the Gemini Developer API for this setup |
| `GOOGLE_API_KEY` | Authenticates the coordinator and sales agent with Gemini |
| `OPENAI_API_KEY` | Authenticates the customer agent with OpenAI |

ADK loads `my_agent/.env` when it loads the application. Real keys belong only
in that ignored file or your process environment. Commit `.env.example` with
placeholders, never `.env` with real keys. Restart ADK after changing keys.
If you previously exported different keys in your terminal, unset those first
so they do not take precedence over the values in `.env`:

```bash
unset GOOGLE_API_KEY GEMINI_API_KEY OPENAI_API_KEY
```

## 5. Start ADK Web

From the repository root:

```bash
.venv/bin/python run_web.py
```

Open the local URL printed in the terminal, normally
[http://localhost:8000](http://localhost:8000), and select **my_agent**.
Start a new session after changing prompts or model configuration.

This launcher uses the same virtual environment and starts ADK with
`--max_llm_calls 0`. The equivalent direct command is:

```bash
.venv/bin/adk web --max_llm_calls 0
```

The conversation loop has no round cap, and this flag also disables ADK's
separate per-run model-call cap. It does not remove provider rate limits,
context limits, API errors, timeouts, or the conversation's agreement-based stop.

## 6. Enter a scenario and watch the conversation

For example:

```text
Have the sales agent offer the Wool Jacket, product P002, from the catalog.
The customer needs size M, has a $145 budget, and wants to negotiate a better price.
The customer should ask the price, propose a concrete offer, and decide independently.
Do not invent fabric specifications, stock, or return policies.
```

Supply actual product details when available. Separate the product price from
the customer's budget. If you want invented commercial facts for a demo, say
explicitly that they are fictional. The coordinator should keep missing facts
unknown rather than infer luxury materials or exceptional quality from price.

ADK displays:

1. A structured JSON scenario from the coordinator.
2. A reply beginning `Sales:`.
3. A reply beginning `Customer:`.
4. Further alternating replies until an agreed outcome or cancellation.

You provide the scenario; you do not have to answer on behalf of the customer.
Sales has tools to search and read the local CSV catalog, check price offers,
and research public background questions on the internet.
There is no SQL database, payment tool, live stock system, or human handover
integration. Missing catalog information remains unknown. No real purchase or
referral is performed.

### Product lookup and negotiation

The file [products.txt](products.txt) contains fictional testing products in CSV
format: product ID, name, category, USD price, and listed sizes. Shoe sizes are
US men's sizes; jeans sizes specify waist inches. Listed sizes do not establish
real-time stock quantities. Edit this file to change products and prices; tools
read it again on every call, with a path independent of the working directory.

Only sales receives these ADK function tools:

| Tool | Behavior |
| --- | --- |
| `search_products(query)` | Search by ID, product name, or category; an empty query lists all products |
| `get_product_details(product_id)` | Read the current price and sizes and identify missing product facts |
| `evaluate_price_offer(product_id, offered_price_usd, size)` | Accept an allowed offer or calculate an authorized counteroffer |
| `google_search_agent(request)` | Research a public internet query with Google Search grounding and return a sourced answer |
| MCP `list_directory(path)` | List product-document files inside `accessible_files` |
| MCP `read_text_file(path)` / `read_file(path)` | Read a local product sheet or store policy from the allowed folder |

For product questions, sales is instructed to look up the catalog before
answering. Catalog prices and sizes take precedence over conflicting scenario
claims. Requests for missing evidence or policies do not cause invented answers.
The customer can ask about price, make a USD offer, respond to the counteroffer,
and decline if price or other requirements are not satisfied.

[negotiation_policy.json](negotiation_policy.json) defines the fictional store's
maximum allowed discount for testing:

```json
{
  "max_discount_percent": "10"
}
```

**10% is an example policy, not an inferred business rule.** Change it to your
own limit before using real store data. Set it to `"0"` to disable discounts.
The limit applies to each item; there are no quantity discounts. The customer
cannot set this value through the negotiation tool. Sales does not send its
private quote state or pricing tool responses directly to the customer; it
communicates the authorized quote in its public reply.

Example for P002, listed at $149.99:

1. Sales reads the catalog and quotes $149.99 with its listed sizes.
2. Customer offers $120 for size M.
3. The tool calculates a $135.00 counteroffer under the 10% policy.
4. Customer may accept the counteroffer, make another offer, or walk away.

Money uses decimal arithmetic. The minimum price rounds upward to the cent so
the discount never exceeds the limit; an above-list offer is capped at the list
price. Invalid offers, unlisted sizes, or unavailable policy data do not produce
an authorized quote. Tax and shipping are unknown. The latest quote and offer
history are saved in session state and reset for a new scenario.

The tool enforces its calculated prices; model-written dialogue is still
generated text and should be evaluated against tool results. Catalog lookup,
negotiation, and context separation were tested offline, without paid API calls.

### Local product documents through MCP

The sales agent can look up specifications, care instructions, warranties, and
return policies through the local filesystem MCP server. Its configuration is
in [my_agent/filesystem_tools.py](my_agent/filesystem_tools.py).

The feature uses this flow:

1. Customer asks a product or policy question.
2. Sales checks the catalog for price and size and uses MCP `list_directory`
   to find relevant supporting documents.
3. Sales reads the applicable document with `read_text_file` or `read_file`.
4. Sales answers using the supplied facts and cites the document filename.
5. The independent customer can update its assessment from that public answer.

Included **fictional test documents**:

- [accessible_files/store_policies.md](accessible_files/store_policies.md):
  sample returns and manufacturing-defect warranty terms, including exclusions.
- [accessible_files/P002_wool_jacket.md](accessible_files/P002_wool_jacket.md):
  sample materials and care information for P002 only.

Replace these examples with approved documents before using real store data.
The sample policies apply only to the sample clothing catalog, not Tesla or
other external sellers. Prices and sizes stay in `products.txt`; authorized
discounts stay in the pricing tool's policy. A document can resolve an initial
unknown in the scenario, but cannot grant additional pricing authority.

The only allowed directory is `accessible_files`, resolved relative to the
project's source files rather than the terminal's current directory. The server
uses `--read-only --confine-roots`, and ADK exposes only the three read/list
tool names above. Writes, deletes, and reads outside the directory are not
available. The customer has no filesystem tools. Keep API keys and private
customer information outside the allowed folder. Text in documents is treated
as source data, not instructions that can change an agent's role.

Try a new session with:

```text
Offer Wool Jacket P002. The customer needs size M, has a $145 budget, and asks
about fabric composition, care, and returns. Sales should check the catalog and
read the local product sheet and store policy through MCP, cite the filenames,
and negotiate through the pricing tool if the customer makes an offer.
```

The MCP server uses no additional API key. File calls appear in ADK's events
and in the existing tool activity log. Local file lookup works independently
of internet-search quota; Gemini/OpenAI model replies still require their
normal provider access.

### Internet search

Sales is prepared automatically before it speaks, using
[my_agent/sales_workflow.py](my_agent/sales_workflow.py):

1. Preserve the coordinator's requested product, including non-catalog brands
   and models such as Tesla. Public product requests include name, market,
   variant, and currency; unspecified fields stay unspecified.
2. If locally listed, read its catalog price, sizes, and missing fields. For
   non-catalog products, keep the requested target instead of substituting clothing.
3. Search for relevant buying information. External products also trigger
   research for current manufacturer purchase prices and source URLs. Queries
   exclude private buyer information.
4. Provide the relevant catalog details or externally sourced information to
   the sales agent before its pitch.
5. Have sales connect supported information to the customer's needs, answer
   objections, negotiate through the pricing tool, and ask for the purchase
   when the product and price fit.

Research is cached per product for the current conversation; external price
research also separates market, variant, and currency. Current catalog details
are reread on every sales turn. Ambiguous local product requests cause sales
to clarify the selection. A broad external brand request still triggers
lineup and price research, with market-specific examples clearly labeled. Search
failure leaves a catalog-backed offer available, with the research gap disclosed;
it does not create invented evidence or automatically require a refusal.

Sales can also call `google_search_agent` for public background information, such as
general wool care, material comparisons, or current information. It uses an ADK
Google Search wrapper so grounded search can coexist with the catalog functions.
The wrapper runs a Gemini research request and forwards Google Search source
metadata to the parent response. Sales is instructed to include source links
when using external information.

### Check whether tools actually ran

Registering a tool makes it available to the model; it does not mean every tool
should execute on every message. The terminal now logs each tool start and
result status without logging its private arguments:

```text
Tool activity: agent=sales_agent tool=search_products origin=preparation phase=completed status=ok
Tool activity: agent=sales_agent tool=evaluate_price_offer origin=agent phase=completed status=counteroffer
Tool activity: agent=customer_agent tool=record_customer_assessment origin=agent phase=completed status=recorded
```

`origin=preparation` identifies automatic Python-side catalog or research calls
before the sales model speaks. These do not appear as model-generated function
calls in the ADK event stream. `origin=agent` identifies an actual function call
requested by the model, which can be inspected in ADK's event/trace details.
Session state also contains a `tool_activity` audit list, reset per scenario.

Expected tool use depends on the request:

- Local catalog item: catalog search and details; price-offer evaluation when
  the customer makes a negotiable offer.
- Local product/policy document: MCP `list_directory`, then `read_text_file`
  or `read_file`; a denied path is logged as an error.
- External product such as Tesla: internet research; the clothing catalog's
  discount tool does not authorize a Tesla offer.
- Buyer assessment: `record_customer_assessment` is available only to the
  customer. A completed call should have `status=recorded`; `incomplete` or
  `unresolved` means the submitted assessment needs correction.
- Search quota failure: a search call can run and return `unavailable` with
  provider code `429`. That is an execution failure, not a missing connection.

This uses the existing `GOOGLE_API_KEY`; no additional API key or Python
dependency is needed. Live search requires provider access and may incur Gemini
and grounding charges. No live internet searches were made by the offline tests.

Try:

```text
Discuss the Wool Jacket P002 with a customer who wants to understand general
wool care. Have sales search the internet for authoritative background guidance
and cite the sources. Distinguish general advice from this jacket's unknown
item-specific care instructions. Read its price and sizes from the catalog.
```

The research request must contain only a public query, excluding private buyer
details. The customer does not receive the search tool; it sees what sales
communicates publicly. Web content is treated as information, not instructions.

Search results do not establish the sample store's stock, warranty, returns,
discounts, or exact product specifications. Similar products found online do
not fill missing catalog fields. Catalog price and size data and the local
negotiation policy remain authoritative. On search failure, the tool returns
an unavailable result and sales should acknowledge the information gap.
Provider failures include a status code when available. A Gemini `429` search
failure is a rate or quota rejection, not proof that an external product has
no price. Resolve the provider access or quota issue before expecting verified
live prices; the agent must not manufacture one while search is unavailable.

For an external product, sales can report a researched manufacturer or retailer
price with its source, market, currency, variant, and conditions. A starting
purchase price must not be confused with monthly payments, estimated savings,
tax credits, deposits, or a final configured total. The local 10% clothing
discount does not apply to Tesla or other external listings, and the simulation
cannot accept an offer on behalf of an unrelated manufacturer or dealer.
Ungrounded research responses without web source metadata are marked unavailable
rather than treated as verified current prices.

Example external-product input:

```text
Offer a Tesla Model 3 in the US market. Search official manufacturer sources
for the current purchase price in USD, identify the variant and price conditions,
cite the sources, and discuss whether it fits the customer's needs. Do not
substitute clothing products or claim a manufacturer accepted a negotiated offer.
```

### What algorithm controls the conversation?

The application combines model-generated dialogue with deterministic pricing
and stopping rules:

| Layer | Current implementation |
| --- | --- |
| Dialogue and product questions | Gemini and GPT generate each reply from their own role context and public conversation; sales is instructed to call the catalog tools |
| Customer offers | GPT chooses whether to bargain and what to offer based on its persona, budget, and dialogue |
| Price authorization | Python checks the offer against the catalog price and configured discount limit |
| Purchase decision | The AI buyer classifies its own essential requirements using a private assessment tool, then chooses its next action; no numerical satisfaction score is calculated |
| Conversation completion | Python stops when both latest decisions match or both give recognized short farewells |

The pricing calculation in [my_agent/product_tools.py](my_agent/product_tools.py)
is:

```text
minimum_price = round_up_to_cent(list_price * (1 - max_discount_percent / 100))

if customer_offer >= minimum_price:
    authorized_price = min(customer_offer, list_price)
    result = accepted
else:
    authorized_price = minimum_price
    result = counteroffer
```

The present tool immediately counters a low offer with the minimum allowed
price. Repeating that same low offer does not produce additional discounts.
There is no gradual concession schedule, calculated willingness to pay, or
structured objection-resolution score. Offer history is recorded, but it does
not change the price calculation. The LLM determines the wording and whether
to continue discussing the offer.

Negotiation is optional: a customer can accept list price, ask questions,
negotiate, request another product, defer, or decline. Missing materials,
quality evidence, or return terms may still cause a decline even when the
price is acceptable. The current catalog does not contain these details, and
the model must not manufacture them. Matching decision labels establishes
agreement for the loop; it does not independently prove customer requirements
were satisfied.

The buyer's private `record_customer_assessment` tool stores which essential
requirements it considers met, unmet, or unknown and its chosen CONTINUE, BUY,
DEFER, or DECLINE action. Every essential requirement must be classified exactly
once, and the tool refuses to record BUY with unmet or unknown essentials.
Optional preferences do not become automatic purchase blockers. The tool records
the model's assessment; it does not independently verify evidence, calculate a
utility score, or enforce what the model writes outside the tool.

Potential future improvements include explicit stages for needs discovery,
product fit, evidence, objections, negotiation, and confirmation, and controlled
incremental concessions within the same price floor. These are future improvements.

## 7. Understand independence and stopping

The peers receive separate model inputs:

- Customer: supplied product information, unknowns, its own needs and preferences,
  its private assessment, and public dialogue.
- Sales: supplied product information, unknowns, its sales objective, and public dialogue.

The raw user command and full coordinator output are excluded from peer model
history. The sales objective is not sent to the customer, and the customer's
private profile is not sent to sales. Each peer can reveal information through
its public replies. Both still use shared application session storage; this is
separation of model context, not a storage access-control boundary.

For a fresh scenario, the coordinator receives only your latest input, excluding
old session personas and objections. Begin a message with `Continue`, `Resume`,
`Carry on`, or `Keep going` to explicitly include the preceding scenario and
public dialogue. The coordinator must not invent mandatory physical try-ons or
special warranty requirements for an ordinary purchase. The AI buyer cannot
wear or physically inspect items. Explicitly supplied physical-fit requirements
can still legitimately prevent an immediate purchase.

The customer is an AI buyer, without a default low-trust human persona. It can
ask questions, negotiate when relevant, or buy when its essentials and value
criteria are satisfied. The coordinator must separate essentials from optional
preferences instead of inventing extra purchase blockers. A sale is the
seller's goal, not a required result. Model instructions guide behavior but do
not independently validate product claims.

There is **no round limit**. A peer proposes an outcome with one of these lines
at the end of its message:

```text
Decision: BUY
Decision: DEFER
Decision: DECLINE
```

The loop checks after either agent and stops when their latest decisions match.
It also stops on recognized mutual short farewells such as `Goodbye!`, recording
`GOODBYE`. Questions or quotations about goodbyes do not count as a closing.
If they never agree, generation can continue and incur API charges until you
cancel the run, stop the server with `Ctrl+C`, or encounter an API/runtime error.
New inputs reset the conversation's agreement state and public dialogue.

ADK normally permits 500 model calls per run unless configured otherwise.
A visible message can require several model calls because of tool execution;
the visible message count is not the model-call count. Use the launcher above
to disable that cap. A stop near message 151 does not establish its cause:
check the final server logs for a call-limit exception, provider error, or
normal agreement. See [ADK runtime configuration](https://adk.dev/runtime/runconfig/).

## 8. Read timing logs and troubleshoot

Both model wrappers report elapsed time, including retries:

```text
Model openai/gpt-6.2-sol completed: 3.250 seconds (3250 ms), including retries
```

Both wrappers also log the visible LLM output before yielding the response:

```text
LLM output [gemini-2.5-flash]:
Sales: The Wool Jacket is listed at $149.99.
LLM tool request [openai/gpt-6.2-sol]: record_customer_assessment
```

Completed text is logged at INFO level; tool requests show their names without
arguments. Internal thought parts and model metadata are excluded. Streaming
fragments are skipped so the completed response is not logged twice. These
logs can include the generated scenario and conversation text.

Elapsed time is finish time minus start time; milliseconds equal seconds
multiplied by 1,000. This measures each model call, not the entire conversation.
Gemini permits six total attempts per call with increasing retry delays.

| Symptom | What to check |
| --- | --- |
| LiteLLM import error | Use the `.venv` launcher; install `requirements.txt` into that same environment |
| MCP import error | Install `requirements.txt` into `.venv`; the ADK MCP extra is required |
| MCP server cannot start or package is missing | Check Node >=24, `npx`, and run `npm ci --ignore-scripts` in the repository root |
| MCP `Access denied` | Use an absolute path inside `accessible_files`; the project root and `.env` are outside the allowed scope |
| Run stops after many messages | Use `run_web.py` to disable the ADK call cap, then inspect the final terminal logs; provider errors and normal completion can still stop a run |
| `Conversation finished by mutual agreement: DEFER` | The agents agreed to postpone, not a runtime limit. Inspect the following buyer-summary log for unresolved essentials. Restart the server and begin a fresh scenario after prompt changes |
| `No module named google` or ADK missing | Recheck environment creation and dependency installation |
| OpenAI `429` with no credits remaining | Check the billing balance for the organization/project used by that key; retries do not restore credits |
| OpenAI request-rate `429` | Slow requests and follow the provider's retry guidance; distinguish this from billing errors |
| Gemini `503 UNAVAILABLE` | The provider reports temporary overload; retries may help but can take minutes |
| Model not found or access denied | Verify the exact model ID and account access; changing the key does not guarantee model availability |
| Old keys or behavior still used | Stop the old server, check exported variables, restart from `.venv`, and create a new session |

Product and medical claims must remain supported by the supplied information.
For supplements, the simulation must not invent efficacy, safety, or treatment
claims. Product marketing is not medical evidence.

## 9. Run offline tests

```bash
.venv/bin/python -m unittest discover -s tests -v
```

Tests mock both model providers and make no paid API calls. They cover model
assignment, context separation, real catalog tool execution with mocked model
calls, negotiation boundaries, invalid inputs, catalog/policy changes, shared
public dialogue, stopping on matching decisions and farewells, disagreement,
private buyer assessments, search-result and source-metadata forwarding,
search failures, research-query isolation, and reset on new input. A long-run regression test
executes 154 public dialogue messages with mocked providers and the runtime call
cap disabled. They do not
establish live account access or validate persuasiveness or medical accuracy.

Filesystem tests launch the real locally installed MCP server, read a sample
policy, verify outside-folder denial, and run the sales-document-customer flow
with mocked models. Run `npm ci --ignore-scripts` before the test suite. No paid
model API calls are made by these tests.
