# ReAct agent: scenarios

How the plain ReAct loop should handle each kind of question. Use these to check traces in Langfuse.

Each table row is one agent turn and what the tools return. A run ends when the agent replies without tool calls. That reply is the answer, and `run()` only strips quotes and a trailing period.

**Part A** covers the question types. **Part B** covers how the loop behaves when something goes wrong.

---

## Part A: question types

### 1. Reason only

> ".rewsna eht sa 'tfel' drow eht fo etisoppo eht etirw"

| Turn | Agent does | Tools return |
|---|---|---|
| 1 | Reverses the text, follows the instruction → `right` | → END |

- **Answer:** `right`
- **Check:** 1 turn, 0 tool calls.

### 2. Reason + Python

> "Table defines * on S. Which elements break commutativity?"

| Turn | Agent does | Tools return |
|---|---|---|
| 1 | `run_python`: check `a*b != b*a` for all pairs, print the elements | `b, e` |
| 2 | Sorts, joins with `", "` → `b, e` | → END |

- **Answer:** `b, e`
- **Check:** the agent runs the check instead of working it out in its head.

### 3. Wikipedia lookup

> "How many studio albums did Mercedes Sosa publish between 2000 and 2009?"

| Turn | Agent does | Tools return |
|---|---|---|
| 1 | `search_wiki("Mercedes Sosa discography")` | Start of page + headings, full text stored |
| 2 | `read_stored(key, section="Studio albums")` or `wikipedia_tables(title, match="Studio")` | Album list |
| 3 | Counts albums from 2000–2009 → `3` | → END |

- **Answer:** `3`

### 4. Multi-hop web search

> "The actor who played Ray in the Polish Everybody Loves Raymond: what role did they play in Magda M.?"

| Turn | Agent does | Tools return |
|---|---|---|
| 1 | `search_web("Polish Everybody Loves Raymond Ray actor")` | Actor name in the snippets |
| 2 | `search_web("<actor> Magda M. role")` | Role |
| 3 | First name only → `Wojciech` | → END |

- **Answer:** `Wojciech`
- **Check:** hop 2 needs hop 1's result, so no parallel calls here.

### 5. Search + fetch page chain

> "Universe Today article from June 6 2023 → linked paper → NASA award number"

| Turn | Agent does | Tools return |
|---|---|---|
| 1 | `search_web(article)` | Article URL |
| 2 | `fetch_page(article_url)` | Headings + start of page |
| 3 | `read_stored("web:<url>", keyword="paper")` | Paper link |
| 4 | `fetch_page(paper_url)` | Headings + start of page |
| 5 | `read_stored("web:<paper_url>", keyword="award")` | Award number |
| 6 | `<award number>` | → END |

- **Check:** the agent uses `read_stored` instead of fetching the same page again. At 6 turns, this is one of the longest runs and well inside `recursion_limit = 30`.

### 6. YouTube with transcript

> "What does Teal'c say in response to 'Isn't that hot?'"

| Turn | Agent does | Tools return |
|---|---|---|
| 1 | `get_youtube_transcript(video_id)` | Transcript |
| 2 | Finds the line after the question → `Extremely` | → END |

- **Answer:** `Extremely`

### 7. YouTube without transcript (visual)

> "What's the highest number of bird species on camera at the same time?"

| Turn | Agent does | Tools return |
|---|---|---|
| 1 | `get_youtube_transcript(video_id)` | Nothing useful |
| 2 | `search_web(video title + "bird species")` | Some hints |
| 3 | Best guess → `<n>` | → END |

- **Answer:** a best guess. Accept that this one may be lost.
- **Check:** the agent stops and guesses. If it keeps searching, it hits `recursion_limit` and the answer becomes `unknown` (see scenario 14).

### 8. Audio file

> Strawberry pie `.mp3`: "List the filling ingredients."

The first message includes: `Attached file: <path> (type: audio)`

| Turn | Agent does | Tools return |
|---|---|---|
| 1 | `transcribe_audio(path)` | Transcript |
| 2 | Picks out the ingredients, sorts them → `a, b, c` | → END |

- **Answer:** comma list, alphabetical.

### 9. Python file

> "What's the final numeric output of the attached code?"

The first message includes: `Attached file: <path> (type: python)`

| Turn | Agent does | Tools return |
|---|---|---|
| 1 | `read_file(path)` | The code |
| 2 | `run_python` with the code | Output |
| 3 | Reads the last number → `0` | → END |

- **Answer:** `0`
- **Check:** the agent runs the code instead of guessing its output.

### 10. Excel file

> "Total food sales, not drinks, in USD with 2 decimals."

| Turn | Agent does | Tools return |
|---|---|---|
| 1 | `read_excel(path)` | Sheets as markdown, so the agent sees the columns |
| 2 | `run_python`: pandas, sum the food columns, format `"{:.2f}"` | `89706.00` |
| 3 | `89706.00` | → END |

- **Answer:** `89706.00`
- **Check:** the agent sums with code, not by reading the markdown table.

### 11. Image file

> Chess position `.png`: "Black to move. What's the winning move?"

`first_message()` adds the image, so the model sees it on turn 1.

| Turn | Agent does | Tools return |
|---|---|---|
| 1 | Reads the board → FEN → `run_python(best move)` (optional) | Best move |
| 2 | `Rd5` | → END |

- **Answer:** `Rd5` (algebraic notation)

---

## Part B: loop behaviour

### 12. Parallel tool calls

> "Population of X and Y: which is larger, and by how much?"

| Turn | Agent does | Tools return |
|---|---|---|
| 1 | `search_wiki("X")` **and** `search_wiki("Y")` in one message | Both results, run together |
| 2 | `run_python(difference)` | Number |
| 3 | Answer | → END |

- **Check:** 3 turns, not 4.

### 13. Tool error

> A page returns 404, a tool times out, or search is rate limited.

| Turn | Agent does | Tools return |
|---|---|---|
| n | `fetch_page(url)` | `ERROR: ... Try another URL from the search results.` |
| n+1 | `fetch_page(other_url)` or `search_web(new query)` | |

- **Check:** the run keeps going, and the agent doesn't repeat the call that failed.

### 14. Recursion limit hit

> A hard search where the agent keeps calling tools.

1. agent ⇄ tools for about 15 turns.
2. LangGraph raises `GraphRecursionError`.
3. `run()` catches it and saves `unknown`.

- **Result:** `unknown`. Whatever the agent found is lost.
- **Check:** how often this happens. If it's common, add the step budget from "Later" in `pseudo_code.md`.

### 15. Answer with extra words

> The agent replies "The answer is 42." instead of "42".

1. The last message has no tool calls → END.
2. `run()` strips the trailing period: `The answer is 42`.

- **Result:** wrong format, so the answer is marked wrong.
- **Check:** how often this happens. Fix the prompt first. If that isn't enough, add a formatter node.

### 16. Empty reply

> Gemini returns no text and no tool calls.

1. No tool calls → END.
2. `run()` gets an empty string and saves `unknown`.

- **Result:** `unknown`. The answer is never an empty string.

### 17. LLM error (429 / timeout)

1. `.with_retry` tries the call up to 3 times.
2. If it still fails, the exception leaves the graph.
3. `run()` catches it, saves `unknown` and moves to the next question.

- **Check:** one failed question doesn't stop the evaluation.

### 18. Missing attached file

> The task has a file path, but the file isn't on disk.

1. `first_message()` finds no image, so it sends the question text only.
2. `agent` → `read_file(path)` → `ERROR: ...` → answers without the file.

- **Check:** `first_message()` never raises.
