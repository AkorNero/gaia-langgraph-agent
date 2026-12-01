# GAIA LangGraph agents

Two agents built with LangGraph to answer questions from the [GAIA benchmark](https://huggingface.co/datasets/gaia-benchmark/GAIA). I built them for the final assessment of the Hugging Face Agents Course. Both use the same tools but work differently:

- **Planner–worker agent** ([parallel_multi_agent/](parallel_multi_agent/)): splits a question into small steps, sends each step to a specialised worker with the right tools, and checks its own answer before returning it.
- **ReAct agent** ([react_agent/](react_agent/)): one model with every tool, in a loop. It calls tools, reads the results and repeats until it can answer.

It is a work in progress. Both graphs are built, and each has a script that runs one sample question. The runner that answers every question and submits the results is still to come (see [How it can be improved](#how-it-can-be-improved)).

**Planner–worker agent**, with the worker subgraph expanded:

![Planner–worker graph](parallel_multi_agent/main_xray.png)

**ReAct agent:**

```mermaid
graph LR
    S([start]) --> agent
    agent -. tool calls .-> tools
    tools --> agent
    agent -. answer .-> E([end])
```

## Technologies

**Agent**
- [LangGraph](https://langchain-ai.github.io/langgraph/): the planner–worker graph with its per-step worker subgraph, and the ReAct graph. Both use `ToolNode` loops for tool calls.
- [LangChain](https://python.langchain.com/): chat prompt templates and tool definitions.
- Google Gemini (`gemini-3.5-flash-lite`) through `langchain-google-genai`: planning, structured output and tool calling in the planner–worker agent, and the model behind the ReAct agent.
- OpenAI (`gpt-6-luna`) through `langchain-openai`: the planner–worker agent's verifier.
- Pydantic: typed graph state and structured outputs for the plan and the verifier's verdict.

**Tools**
- Tavily: web search and page text.
- `wikipedia` and pandas `read_html`: Wikipedia article text and tables. The article text leaves tables out, so tables get their own tool.
- `youtube-transcript-api`: YouTube transcripts.
- OpenAI Whisper (`whisper-1`): audio transcription.
- pandas and openpyxl: CSV and Excel files.
- Docker: an optional sandbox for running Python code.

**Observability**
- [Langfuse](https://langfuse.com/): traces of each run, filtered to drop noisy internal spans, and prompt management with local fallback prompts.

**Data and tooling**
- Hugging Face `datasets` and `huggingface_hub`: the GAIA validation set and its attached files.
- uv for dependencies, mise for the Python and uv versions, Ruff for linting and formatting, ty for type checking, pytest for unit tests.
- GitHub Actions: runs Ruff, ty, pytest and a `pip-audit` dependency check, then posts a summary on pull requests from this repository. Pre-commit hooks run Ruff on each commit, and ty and pytest before each push.

## Features

**Planner–worker agent**

- **Planning:** the planner turns a question, plus any attached file, into a list of typed steps (`search`, `file`, `code` or `reason`), each of which can depend on earlier steps.
- **Parallel steps:** the dispatcher uses `Send` to run every step whose dependencies are done at the same time, and gives each worker the results it depends on.
- **Specialised workers:** each step type has its own agent with its own set of tools. The search, file and code workers can all search the web, fetch pages and read stored results. They also have:
  - Search: Wikipedia text, Wikipedia tables, YouTube transcripts.
  - File: audio transcription, CSV/Excel reading, plain text and image reading. Image attachments are sent to the model directly.
  - Code: Python execution.
  - Reason: no tools, for steps the model can do itself.
- **Verification and retries:** the verifier checks the draft answer. If it isn't correct, the planner gets the feedback and tries again, until the retry limit is reached (2 failed checks by default). Step results the verifier marks as good are kept as known facts, so the next plan doesn't need to find them again.
- **Answer formatting:** a final step rewrites the draft for GAIA's exact-match rules.

**ReAct agent**

- **One loop, all ten tools:** the model chooses what to call at each turn, and the loop ends when it replies without a tool call. It can make several independent tool calls in one turn, and `ToolNode` runs them in parallel.
- **Attachments in the first message:** the message includes the question and the attached file's path and type. PNG and JPEG images are included directly. If an image can't be read, the agent continues with the text only.
- **Answer formatting in the prompt:** the system prompt contains the exact-match rules, so there is no separate formatter step. The code only does a small clean-up of quotes and full stops.
- **Failed runs still return an answer:** model calls are tried up to three times, and the loop is limited to about 15 turns. If a run still fails or the reply is empty, the error (if any) is logged and the answer is `unknown`.

**Shared by both agents**

- **Short tool results:** web pages, Wikipedia articles, individual tables and long transcripts are stored in memory, and the model sees only a limited part. It can read more by section, keyword or position with `read_stored`. Web, Wikipedia, transcript and audio results are cached while the process runs.
- **Python execution:** `run_python` uses a Docker container with no network, read-only data folders and limited resources. If Docker or the sandbox image isn't available, it uses a local process with resource limits and without the API keys in its environment. Both have a 30-second timeout and trimmed output.
- **Tool errors returned, not raised:** tools return readable messages for common errors (ambiguous Wikipedia page, missing transcript, timeout), and `ToolNode` turns any other tool exception into a message. The agent can then try again or choose another tool.
- **Tracing:** each run started with an agent's `run()` function is traced in Langfuse with a session ID and tags.
- **Question loading:** fetches the assessment questions from the course API and joins them with the GAIA validation set to get file attachments.

## The process

I started on paper. In [ref/parallel_worker/scenarios.md](ref/parallel_worker/scenarios.md) I worked through the kinds of GAIA questions the agent would meet: reversed text, logic tables, Wikipedia lookups, multi-hop searches, YouTube videos, and audio, Python and Excel attachments. For each one I traced the tool calls that should solve it. That led to the design in [ref/parallel_worker/pseudo_code.md](ref/parallel_worker/pseudo_code.md): a planner that writes steps, workers that run them (in parallel when they don't depend on each other), and a verifier that can send the question back to the planner with feedback.

Next I built the tools in [tools.py](tools.py) and tested each one on real GAIA questions. Then I built the worker as its own subgraph, with one agent and one tool node per step type, so a step can call tools in a loop until it has a result. After that, I added Langfuse tracing and moved the step prompt into Langfuse prompt management, keeping a fallback in the code.

I then changed the tools to store long results instead of sending them to the model in full. Next came the dispatcher, verifier and formatter that complete the main graph, along with unit tests and the Docker sandbox for `run_python`. I later added known facts, so that a retry keeps the good results from earlier attempts, and set up CI.

With the planner–worker agent in place, I built a ReAct agent using the same tools. I started on paper again: [ref/react/pseudo_code.md](ref/react/pseudo_code.md) has the design, and [ref/react/scenarios.md](ref/react/scenarios.md) covers the same kinds of questions, plus what should happen when something goes wrong, such as a tool error, the step limit or an empty reply. LangChain's `create_agent` can build this loop in one line, but I wrote the graph by hand because that was the point of the course. I kept it to two nodes and one state field, `messages`. The design notes list possible additions, such as a formatter node, to make only if the traces show they are needed.

## What I learned

- When a compiled subgraph is used as a node, LangGraph copies back only the state keys that the parent and the subgraph both define. The worker state has to share `step_results` with the main state for results to come back.
- A custom reducer can do more than append. Mine treats `None` as "reset", so a re-plan can clear the old step results.
- `wikipedia`'s page text drops tables, and many GAIA answers are in tables, so a separate `read_html` tool was needed.
- Tool descriptions matter. The YouTube tool works only when the model passes the bare video ID, so the docstring says so with an example.
- LangGraph traces are noisy by default. Filtering spans such as `__start__` and `tools_condition` makes Langfuse traces much easier to read.
- LangGraph's `recursion_limit` counts graph steps, not agent turns. Each ReAct loop takes two steps (`agent` and `tools`), so a limit of 30 allows about 15 turns.
- Without a formatter node, the ReAct prompt has to contain all the answer-format rules. An answer such as "The answer is 42" would fail an exact-match check.
- LangChain prompt templates treat curly braces as variables, so the ReAct system prompt can't contain literal, unescaped braces.

## How it can be improved

- Add a runner ([run.py](run.py) is empty for now) that answers every question and submits to the course API.
- Run both agents on the same questions and compare their answers and traces.
- Keep what the ReAct agent has found when it reaches the step limit. Its answer is currently `unknown`. One option is a final model call without tools, so it can answer with what it has.
- Add the ReAct agent's error handling to the planner–worker agent, where a failed model call can still end the run. [ref/revisit.md](ref/revisit.md) lists the weak points.
- Handle videos that have no transcript. The agents can't watch the video, so they can only search for clues and guess.
- Make the Docker sandbox required for `run_python`. The local fallback is not a sandbox: code can still read files and use the network.
- Fix `wikipedia_tables` for pages without tables. It currently raises an `ImportError`, which is recorded as an expected failure in the tests.
- Add tests for the two graphs. The unit tests currently cover the tools, their helpers and the result store.

## Running the project

**Prerequisites:** [mise](https://mise.jdx.dev/), or Python 3.12+ and [uv](https://docs.astral.sh/uv/). You also need accepted access to the gated [GAIA dataset](https://huggingface.co/datasets/gaia-benchmark/GAIA) on Hugging Face. Docker is optional, but recommended for running Python code safely.

```bash
mise install   # installs Python and uv from mise.toml (skip if you already have them)
uv sync        # installs dependencies into .venv
docker build -t agent-sandbox -f sandbox.Dockerfile .   # optional: builds the run_python sandbox
```

Create a `.env` file in the project root with these variables:

| Variable | Used for |
|---|---|
| `GOOGLE_API_KEY` | Gemini |
| `OPENAI_API_KEY` | Whisper audio transcription and the planner–worker verifier. Both agents need it to start |
| `TAVILY_API_KEY` | Web search and page fetching. Both agents need it to start |
| `HF_TOKEN` | Downloading the GAIA dataset |
| `HF_ASSESMENT_API_ENDPOINT` | The course's questions API |
| `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_BASE_URL` | Tracing and prompt management |
| `LANGFUSE_TRACING_ENVIRONMENT` | Optional: labels traces by environment |
| `SANDBOX_IMAGE` | Optional: sandbox image name (default `agent-sandbox`) |
| `SANDBOX_DATA_DIRS` | Optional: folders the sandbox can read (default: the Hugging Face cache) |

Then run:

```bash
uv run tools.py   # smoke-tests every tool (needs the GAIA files already downloaded locally)
uv run python -m react_agent.main_graph   # runs the ReAct agent on a sample question and prints the answer
uv run python -m parallel_multi_agent.main_graph   # runs the planner–worker agent on a sample question and prints the answer
uv run python -m parallel_multi_agent.worker_graph   # runs one worker step on a sample question, prints the result and redraws worker.png
```

To use your own question, change the sample at the bottom of the agent's `main_graph.py`.

Run the unit tests, which don't need real API keys:

```bash
uv run pytest -q
```

Each agent uses its prompts from Langfuse if they exist and falls back to the prompts in the code if they don't:

| Agent | Langfuse prompts | Fallbacks |
|---|---|---|
| ReAct | `react/agent` | [react_agent/prompt.py](react_agent/prompt.py) |
| Planner–worker | `main-graph/planner`, `main-graph/verifier`, `main-graph/formatter`, `worker-sub-graph/step` | [parallel_multi_agent/prompts.py](parallel_multi_agent/prompts.py) |
