# Project_with_Google_ADK

Two peer agents simulate a sales conversation: `customer_agent` explains needs
and concerns, and `sales_agent` responds with questions and recommendations.
The root loop runs three rounds (six model calls), with shared conversation
history and the latest replies saved as `customer_message` and `sales_message`.
The loop coordinates turns without making its own model calls.

Run `adk web` from this directory, select `my_agent`, and enter a scenario such as:

> Simulate a customer buying a laptop for programming with an $800 budget.
> Use hypothetical products and prices. Prioritize battery life and portability.

Both agents use the existing `gemini-2.5-flash` configuration. Each model call
logs its elapsed time, including retries. Change `max_iterations` in
`my_agent/agent.py` to adjust the number of rounds. Six total attempts are allowed
per model call, so overloaded requests can still take several minutes.

The conversation is a simulation; no orders or payments are made. Workflow
behavior was verified using simulated model responses, without live API calls.
