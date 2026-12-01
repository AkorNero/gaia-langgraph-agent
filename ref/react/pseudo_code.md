# ReAct agent: pseudo code

A plain ReAct agent: one LLM with every tool runs a loop of **think → call tools → read results → repeat → answer**.

```
START → agent ⇄ tools
          ↓
         END
```

- **`agent`:** the LLM with all tools bound. It reads the messages and either calls tools or answers.
- **`tools`:** `ToolNode` runs the tool calls and adds the results to the messages.
- **Route:** `tools_condition` sends tool calls to `tools` and everything else to `END`.

The loop stops when the model replies without tool calls. That last message is the answer.

## Key choices

| Choice | Why |
|---|---|
| Two nodes, prebuilt route | The smallest ReAct graph. Every part is visible and easy to change. |
| Built by hand, not `create_agent` | `langchain.agents.create_agent` builds the same graph in one line, but building it by hand is the point of the course. |
| First message built in `run()` | The question, file path and image go into the first `HumanMessage`, so the graph doesn't need a `prepare` node. |
| Parallel tool calls allowed | One AI message can hold several tool calls, and `ToolNode` runs them together. |
| `recursion_limit` is the only stop | If the model never stops calling tools, LangGraph raises `GraphRecursionError`. `run()` catches it and saves `unknown`. |
| Answer cleanup in `run()`, no formatter node | The prompt asks for only the answer. `run()` strips quotes and a trailing period. |
| Prompt from Langfuse, with a fallback | Same pattern as `parallel_multi_agent/prompts.py`: `react/agent`. |

## Files

| File | Contents |
|---|---|
| `react_agent/config.py` | Done: env, `langfuse`, `llm_gemini` |
| `react_agent/data_models.py` | `FileType`, `EXT_TO_TYPE`, `ReactState` |
| `react_agent/prompt.py` | `agent_prompt` and its fallback |
| `react_agent/main_graph.py` | `agent` node, graph, `app`, `first_message()`, `run()` |

## State

Only `messages` is needed. Everything about the task goes into the first message.

```python
class ReactState(BaseModel):
    messages: Annotated[list[AnyMessage], add_messages] = Field(default_factory=list)
```

`invoke()` returns a plain dict, so read the result with `result["messages"]`.

## Tools and chain

```python
ALL_TOOLS = [
    search_web, fetch_page, read_stored,        # web
    search_wiki, wikipedia_tables,              # wikipedia
    get_youtube_transcript,                     # video
    transcribe_audio, read_excel, read_file,    # files
    run_python,                                 # code
]

agent_llm   = llm_gemini.bind_tools(ALL_TOOLS).with_retry(stop_after_attempt=3)
agent_chain = agent_prompt | agent_llm
```

`.with_retry` retries a failed LLM call (a 429 or a timeout) before the error leaves the graph.

## Graph

```python
def agent(state: ReactState) -> dict:
    return {"messages": [agent_chain.invoke({"messages": state.messages})]}

flow = StateGraph(ReactState)
flow.add_node("agent", agent)
flow.add_node("tools", ToolNode(ALL_TOOLS, handle_tool_errors=True))

flow.add_edge(START, "agent")
flow.add_conditional_edges("agent", tools_condition)   # → "tools" or END
flow.add_edge("tools", "agent")

app = flow.compile(name="react-agent", checkpointer=InMemorySaver())
```

`handle_tool_errors=True` sends a tool's error back to the agent as text, so a failing tool never stops the run.

**Step count:** one loop is 2 supersteps (agent + tools). With `recursion_limit = 30`, the agent gets about 15 turns.

## First message

Built in `run()` before `invoke()`. It never raises: if the image is missing, it sends the text only.

```
first_message(task):
    file_type = EXT_TO_TYPE.get(extension, "other") if file_path else "none"
    text = "Question: " + question
    if file_path:
        text += "Attached file: " + file_path + " (type: " + file_type + ")"

    content = [text]
    if file_type == "image" and file exists:
        content += [image block (base64, mime)]

    return HumanMessage(content)
```

Other files (audio, python, excel) are left to the agent: it sees the path and calls `transcribe_audio`, `read_file` or `read_excel`.

## Prompt

A system message, then `MessagesPlaceholder("messages")`.

- You answer one question. Think, call tools, read the results, repeat.
- When lookups don't depend on each other, make several tool calls in one turn.
- Don't guess facts you can look up, and don't guess code output: run it.
- `fetch_page` and `search_wiki` store the full text. Use `read_stored` for a section or keyword instead of fetching again.
- On `ERROR: ...`, try another query, URL or tool. Don't repeat the same call.
- Don't keep searching forever. When you have enough, answer.
- **When done, reply with only the answer, with no explanation.** Follow the answer-format rules (numbers without units or commas unless asked, short strings, comma lists).

The last rule replaces the formatter node, so it has to carry the formatting rules from `main-graph/formatter`.

## Run

```
run(task):
    config = {
        thread_id: task.task_id,
        recursion_limit: 30,
        callbacks: [langfuse handler],
    }
    try:
        result = app.invoke({messages: [first_message(task)]}, config)
        last   = result["messages"][-1]
        answer = last.text.strip().strip('"').rstrip(".")
    except Exception:             # GraphRecursionError, LLM errors after retries
        log error
        answer = ""

    return answer or "unknown"
```

Then loop over the questions and save each answer. One failed question never stops the evaluation.

## Examples

**Sequential (chess image):**

| Turn | Agent does | Tools return |
|---|---|---|
| 1 | Reads the board from the image → FEN → `run_python(best move)` | `Rd5` |
| 2 | `Rd5` | → END |

**Parallel (two lookups):**

| Turn | Agent does | Tools return |
|---|---|---|
| 1 | `search_wiki("X")` and `search_wiki("Y")` in one message | Both results, run together |
| 2 | Combines them → answer | → END |

## Later, only if traces show the need

| Problem in traces | Fix |
|---|---|
| Answers come with extra words | Add a formatter node between `agent` and `END`. |
| Many questions hit `recursion_limit` | Add a step counter and one last call with `tool_choice="none"`, so the agent answers with what it found. |
| The agent repeats the same call | When the same tool and arguments repeat, add the message "You already called this. Try something else." |
| Context grows too large | Trim old tool messages and keep the last N results. |
