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

## 1. Check prerequisites

You need:

- Python **3.11 or newer** for the current dependencies.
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
The clone URL above uses the existing repository name; see the rename section
below for the requested new name.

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
.venv/bin/adk web
```

Open the local URL printed in the terminal, normally
[http://localhost:8000](http://localhost:8000), and select **my_agent**.
Start a new session after changing prompts or model configuration.

## 6. Enter a scenario and watch the conversation

For example:

```text
Have the sales agent offer a wool jacket priced at $299.
The customer needs a winter jacket, has a $350 budget, and is cautious about quality.
Supplied product information: 100% wool outer fabric, polyester lining,
dry-clean only, and a 14-day return policy for unworn items.
Do not assume other product features or guarantees.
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
There is currently **no product database, search tool, payment tool, or real
human handover integration**. The salesperson cannot verify missing information
outside the supplied scenario. No real purchase or referral is performed.

## 7. Understand independence and stopping

The peers receive separate model inputs:

- Customer: supplied product information, unknowns, its own persona, and public dialogue.
- Sales: supplied product information, unknowns, its sales objective, and public dialogue.

The raw user command and full coordinator output are excluded from peer model
history. The sales objective is not sent to the customer, and the customer's
private profile is not sent to sales. Each peer can reveal information through
its public replies. Both still use shared application session storage; this is
separation of model context, not a storage access-control boundary.

The customer may buy, defer, or decline. A sale is the seller's goal, not a
required result. Model instructions guide behavior but do not guarantee realism
or independently validate product claims.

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

## 8. Read timing logs and troubleshoot

Both model wrappers report elapsed time, including retries:

```text
Model openai/gpt-6.2-sol completed: 3.250 seconds (3250 ms), including retries
```

Elapsed time is finish time minus start time; milliseconds equal seconds
multiplied by 1,000. This measures each model call, not the entire conversation.
Gemini permits six total attempts per call with increasing retry delays.

| Symptom | What to check |
| --- | --- |
| LiteLLM import error | Run `.venv/bin/adk web`; install `requirements.txt` into that same environment |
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
assignment, context separation, shared public dialogue, stopping on matching
decisions and farewells, disagreement, and reset on new input. They do not
establish live account access or validate persuasiveness or medical accuracy.

## 10. Rename the GitHub repository

Requested repository name: **peer-collaboration-between-agents**.
Changing this README title does not rename the repository on GitHub.

1. Open the [current repository settings](https://github.com/Dhakal29/Project_with_Google_ADK/settings).
2. Under **General**, find **Repository name**.
3. Enter `peer-collaboration-between-agents` and click **Rename**.
4. After the rename succeeds, update your local Git remote:

   ```bash
   git remote set-url origin git@github.com:Dhakal29/peer-collaboration-between-agents.git
   git remote -v
   ```

5. Future clones can use:

   ```bash
   git clone https://github.com/Dhakal29/peer-collaboration-between-agents.git
   ```

GitHub redirects the old repository URL after a rename, but recommends updating
local remote URLs. See [GitHub's repository rename instructions](https://docs.github.com/en/repositories/creating-and-managing-repositories/renaming-a-repository).
