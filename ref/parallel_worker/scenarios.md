# Scenarios

How the agent should handle each kind of question.

| # | Scenario | Main tools | Answer |
|---|---|---|---|
| 1 | Reason only | none | `right` |
| 2 | Reason + Python | `run_python` | `b, e` |
| 3 | Wikipedia lookup | `wikipedia` | `3` |
| 4 | Multi-hop web search | `web_search` ×2 | `Wojciech` |
| 5 | Search + fetch page | `web_search`, `fetch_page` | award number |
| 6 | YouTube with transcript | `youtube_transcript` | `Extremely` |
| 7 | YouTube without transcript | `youtube_transcript`, `web_search` | best guess |
| 8 | Audio file | `transcribe` | comma list |
| 9 | Python file | `run_python` | `0` |
| 10 | Excel file | `read_excel`, `run_python` | `89706.00` |
| 11 | Image file | vision, `run_python` | `Rd5` |
| 12 | Error handling | any | never empty |

---

### 1. Reason only

> ".rewsna eht sa 'tfel' drow eht fo etisoppo eht etirw"

1. No file → `agent`.
2. `agent` reverses the text, reads the instruction and answers "right".
3. No tool call → `format_answer`.

**Answer:** `right`

### 2. Reason + Python

> "Table defines * on S. Which elements break commutativity?"

1. No file → `agent`.
2. `agent` → `run_python`: check `a*b != b*a` for all pairs.
3. `tools` → `agent`: reads the output, sorts it, joins with `", "`.
4. → `format_answer`.

**Answer:** `b, e`

### 3. Wikipedia lookup

> "How many studio albums did Mercedes Sosa publish between 2000 and 2009?"

1. No file → `agent`.
2. `agent` → `wikipedia("Mercedes Sosa discography")`.
3. `tools` → `agent`: counts the studio albums in the range.
4. → `format_answer`.

**Answer:** `3`

### 4. Multi-hop web search

> "The actor who played Ray in the Polish Everybody Loves Raymond: what role did they play in Magda M.?"

1. No file → `agent`.
2. `agent` → `web_search("Polish Everybody Loves Raymond Ray actor")`.
3. `tools` → `agent`: gets the actor's name.
4. `agent` → `web_search("<actor> Magda M. role")`.
5. `tools` → `agent`: keeps the first name only.
6. → `format_answer`.

**Answer:** `Wojciech`

### 5. Search + fetch page

> "Universe Today article from June 6 2023 → linked paper → NASA award number"

1. `agent` → `web_search(article)`.
2. `agent` → `fetch_page(article_url)` → finds the paper link.
3. `agent` → `fetch_page(paper_url)` → finds the award number.
4. → `format_answer`.

**Answer:** the award number

### 6. YouTube with transcript

> "What does Teal'c say in response to 'Isn't that hot?'"

1. `agent` → `youtube_transcript(url)`.
2. `tools` → `agent`: finds the line after the question.
3. → `format_answer`.

**Answer:** `Extremely`

### 7. YouTube without transcript (visual)

> "What's the highest number of bird species on camera at the same time?"

1. `agent` → `youtube_transcript(url)` → no useful data.
2. `agent` → `web_search(video title + "bird species")`.
3. `agent` gives its best guess.

**Answer:** a best guess. Accept that this one may be lost.

### 8. Audio file

> Strawberry pie `.mp3`: "List the filling ingredients."

1. File → preprocess: `transcribe(mp3)` → context.
2. `agent` picks out the ingredients, sorts them, makes a comma list.
3. → `format_answer`.

**Answer:** comma list, alphabetical

### 9. Python file

> "What's the final numeric output of the attached code?"

1. File → preprocess: read the source → context.
2. `agent` → `run_python(source)`. Run it, don't guess.
3. `tools` → `agent`: reads the last number.
4. → `format_answer`.

**Answer:** `0`

### 10. Excel file

> "Total food sales, not drinks, in USD with 2 decimals."

1. File → preprocess: `read_excel` → markdown table → context.
2. `agent` → `run_python`: pandas, sum the food columns.
3. `tools` → `agent`: formats with `"{:.2f}"`.
4. → `format_answer`.

**Answer:** `89706.00`

### 11. Image file

> Chess position `.png`: "Black to move. What's the winning move?"

1. File → preprocess: image → vision message.
2. `agent` (vision) reads the board → FEN.
3. `agent` → `run_python(stockfish best move)` (optional).
4. → `format_answer`.

**Answer:** `Rd5` (algebraic notation)

### 12. Error handling

> A tool times out, a page returns 404, or there's a rate limit.

1. `tools` catches the error and returns `"ERROR: ..."` to the agent.
2. `agent` tries another query or another tool.
3. If `recursion_limit` is reached, it gives the best answer so far.

**Answer:** never an empty string
