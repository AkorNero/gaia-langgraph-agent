# Parallel multi-agent: pseudo code

A planner splits the question into steps. Workers run the steps, in parallel where they can. A verifier checks the draft answer and can send it back for a new plan. A formatter writes the final answer.

Code: `parallel_multi_agent/`

```
START → planner → dispatcher ─┬─→ worker ∥ worker ∥ ... → collect → dispatcher (again)
                              └─→ verifier ─┬─→ planner   (retry)
                                            └─→ formatter → END
```

## Types

```python
TaskType = Literal["search", "file", "code", "reason"]
FileType = Literal["none", "image", "audio", "python", "excel", "other"]
Verdict  = Literal["correct", "incorrect", "partial"]
```

## Models

| Model | Fields |
|---|---|
| `Step` | `id`, `task_type`, `instruction`, `depends_on: list[int]` (required; `[]` = can run in parallel) |
| `Plan` | `plan: str`, `steps: list[Step]` |
| `StepResult` | `step_id`, `output` |
| `Check` | `verdict`, `feedback`, `good_steps: list[int]` (steps whose results are correct, even if the draft is wrong) |

### results_reducer

Merges worker results. Sending `None` clears the list, which the planner does on every new plan.

```
results_reducer(old, new):
    if new is None: return []
    return sorted(old + new, by step_id)
```

## State

### AgentState (main graph)

| Group | Fields |
|---|---|
| Input | `task_id`, `question`, `file_path`, `file_type` |
| Control | `plan`, `verdict`, `feedback`, `retries = 0`, `max_retries = 2`, `messages` |
| Work | `step_results` (uses `results_reducer`), `known_facts: list[str]` (appends; kept across retries) |
| Output | `draft_answer`, `answer` |

### WorkerState (worker subgraph)

| Field | Meaning |
|---|---|
| `step` | The step to run |
| `question`, `file_path`, `file_type` | Copied from the main state |
| `context` | Known facts + results of the steps in `depends_on` |
| `messages` | This worker's own agent ⇄ tools conversation |
| `step_results` | The output. Only this key is copied back to the main state (`output_schema=WorkerOutput`). |

---

## Worker subgraph

Runs one step with the agent that fits its `task_type`.

```
START → route_agent ─┬─→ search_agent ⇄ search_tools ─┐
                     ├─→ file_agent   ⇄ file_tools   ─┤
                     ├─→ code_agent   ⇄ code_tools   ─┼─→ finalize → END
                     └─→ reason_agent ────────────────┘
```

### Tools per agent

| Agent | Tools |
|---|---|
| `search_agent` | `search_web`, `fetch_page`, `search_wiki`, `wikipedia_tables`, `read_stored`, `get_youtube_transcript` |
| `file_agent` | `transcribe_audio`, `read_excel`, `read_file`, `search_web`, `fetch_page`, `read_stored` |
| `code_agent` | `run_python`, `search_web`, `fetch_page`, `read_stored` |
| `reason_agent` | none |

All tool nodes are `ToolNode(..., handle_tool_errors=True)`, so tool errors go back to the agent as text.

### Agent nodes

All four agents use the same `step_prompt`, with these variables:

```
question     = w.question
instruction  = w.step.instruction
context      = "Result from earlier steps: " + w.context      (if any)
file         = "Attached file (<type>): <path>"               (if any)
messages     = w.messages
```

`file_agent` also attaches the image on its first turn:

```
if file_type == "image" and messages is empty:
    extra = [HumanMessage(text + base64 image)]
reply = file_chain.invoke(vars with messages + extra)
return {messages: extra + [reply]}
```

### finalize

```
return {step_results: [StepResult(w.step.id, w.messages[-1].text)]}
```

### Routes

- `route_agent`: returns `w.step.task_type + "_agent"`.
- After `search_agent`, `file_agent` and `code_agent`: `tools_condition`. Tool calls go to the matching tools node, otherwise to `finalize`.
- `reason_agent` always goes to `finalize`.

---

## Main graph

### planner

Makes a plan with structured output (`llm_gemini`). On a retry, it's told what failed and what's already known.

```
previous = ""
if feedback and plan:
    previous = "The last attempt failed. Make a different plan."
             + last plan and steps + draft_answer + feedback
if known_facts:
    previous += "Already established (don't plan steps to find these again):"
             + known_facts

res = planner_chain.invoke(question, file, previous)

return {
    plan: res,
    messages: [Human(question + file + previous), AI(plan + steps)],
    step_results: None,         # clears results from the last attempt
}
```

### dispatcher (route)

Sends every step whose dependencies are done to a worker. When nothing is ready, it goes to the verifier.

```
done  = {r.step_id for r in step_results}
ready = [s for s in plan.steps
         if s.id not in done and all(d in done for d in s.depends_on)]

if no plan or ready is empty:
    log steps that never ran (bad depends_on)
    return "verifier"

return [Send("worker", WorkerState(step=s, question, file_path, file_type,
                                    context=build_context(s.depends_on)))
        for s in ready]
```

`build_context` joins the known facts and the outputs of the steps in `depends_on`.

### collect

Does nothing. It's the join point: it runs once after all parallel workers in a round have finished, then calls `dispatcher` again.

### verifier

Checks the draft with structured output (`llm_openai`, a different model from the planner).

```
draft = last step result (or "")
res = verifier_chain.invoke(question, file, plan, known_facts + step_results, draft)

update = {
    draft_answer: draft,
    verdict: res.verdict,
    feedback: res.feedback,
    known_facts: [instruction + " → " + output for steps in res.good_steps],
}
if res.verdict != "correct":
    update.retries = retries + 1
return update
```

### route_verdict (route)

| Condition | Next |
|---|---|
| `verdict == "correct"` | `formatter` |
| `retries >= max_retries` | `formatter` |
| otherwise | `planner` |

### formatter

```
reply  = formatter_chain.invoke(question, draft_answer)
answer = reply.text.strip().strip('"').rstrip(".")
return {answer: answer or "unknown"}
```

### Graph

```python
flow.add_edge(START, "planner")
flow.add_conditional_edges("planner", dispatcher, ["worker", "verifier"])
flow.add_edge("worker", "collect")
flow.add_conditional_edges("collect", dispatcher, ["worker", "verifier"])
flow.add_conditional_edges("verifier", route_verdict, ["planner", "formatter"])
flow.add_edge("formatter", END)

app = flow.compile(name="gaia-agent", checkpointer=InMemorySaver())
```

---

## Examples

**Sequential (chess):** each step needs the one before it.

| Step | Type | Instruction | depends_on |
|---|---|---|---|
| 1 | file | Read the board, give the FEN | `[]` |
| 2 | code | Best move for black from the FEN | `[1]` |
| 3 | reason | Give the move in algebraic notation | `[2]` |

`planner → worker(1) → worker(2) → worker(3) → verifier → formatter`

**Parallel (two lookups):** steps 1 and 2 run at the same time.

| Step | Type | Instruction | depends_on |
|---|---|---|---|
| 1 | search | Find X | `[]` |
| 2 | search | Find Y | `[]` |
| 3 | reason | Combine X and Y | `[1, 2]` |

`planner → [worker(1) ∥ worker(2)] → collect → worker(3) → verifier → formatter`

---

## Run

`run(state)` wraps one question in a Langfuse trace (one trace per task, grouped by session):

```
config = {
    callbacks: [GraphCallbackHandler()],   # passed down to the workers
    thread_id: state.task_id,
    recursion_limit: 50,
}
result = app.invoke(state, config)
```
