import base64
import logging
import mimetypes
from pathlib import Path

from langchain.messages import HumanMessage
from langfuse import propagate_attributes
from langfuse.langchain import CallbackHandler
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.constants import START
from langgraph.graph import StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from .config import ALL_TOOLS, langfuse, llm_gemini
from .data_models import ReactState, Task
from .prompt import agent_prompt

logger = logging.getLogger(__name__)

RECURSION_LIMIT = 30  # one loop = agent + tools = 2 steps, so about 15 agent turns

agent_llm = llm_gemini.bind_tools(ALL_TOOLS).with_retry(stop_after_attempt=3)
agent_chain = agent_prompt | agent_llm


def agent(state: ReactState) -> dict:
    return {"messages": [agent_chain.invoke({"messages": state.messages})]}


flow = StateGraph(ReactState)
flow.add_node("agent", agent)
flow.add_node("tools", ToolNode(ALL_TOOLS, handle_tool_errors=True))

flow.add_edge(START, "agent")
flow.add_conditional_edges("agent", tools_condition)  # -> "tools" or END
flow.add_edge("tools", "agent")

app = flow.compile(name="react-agent", checkpointer=InMemorySaver())


def first_message(task: Task) -> HumanMessage:
    """The question, the attached file's path and type, and the image itself if it is one.

    Never raises: if the image can't be read, the message has the text only.
    """
    text = f"Question: {task.question}"
    if task.file_path:
        text += f"\n\nAttached file: {task.file_path} (type: {task.file_type})"
    content: list[str | dict] = [{"type": "text", "text": text}]

    if task.file_type == "image" and task.file_path:
        path = Path(task.file_path)
        try:
            data = base64.b64encode(path.read_bytes()).decode()
        except OSError as e:
            logger.warning("task %s: can't read image %s: %s", task.task_id, path, e)
        else:
            mime = mimetypes.guess_type(path.name)[0] or "image/png"
            content.append({"type": "image", "base64": data, "mime_type": mime})

    return HumanMessage(content=content)


def clean_answer(text: str) -> str:
    return text.strip().strip('"').rstrip(".").strip()


def run(task: Task, session_id: str = "dev-react-agent") -> str:
    """Answer one question with a Langfuse trace. Returns "unknown" if the run fails."""
    with (
        langfuse.start_as_current_observation(
            as_type="agent",
            name="gaia-question",
            input={"question": task.question, "file": task.file_path},
            metadata={"task_id": task.task_id, "file_type": task.file_type},
        ) as root,
        propagate_attributes(
            session_id=session_id,
            tags=["langgraph", "react-agent"],
            metadata={"task_id": task.task_id},
        ),
    ):
        try:
            result = app.invoke(
                ReactState(messages=[first_message(task)]),
                config={
                    "callbacks": [CallbackHandler()],
                    "configurable": {"thread_id": task.task_id},
                    "recursion_limit": RECURSION_LIMIT,
                },
            )
            answer = clean_answer(result["messages"][-1].text)
        except Exception as e:  # GraphRecursionError, LLM errors after retries
            logger.exception("task %s failed", task.task_id)
            root.update(level="ERROR", status_message=f"{type(e).__name__}: {e}")
            answer = ""

        answer = answer or "unknown"
        root.update(output={"answer": answer})
    return answer


if __name__ == "__main__":
    try:
        print(
            run(
                Task(
                    task_id="dev-react-1",
                    question="Actor who played Ray in Polish Raymond → role in Magda M.?",
                )
            )
        )
    finally:
        langfuse.flush()  # send buffered spans before the process exits
