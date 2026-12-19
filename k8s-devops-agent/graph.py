import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage
# from langgraph.graph import END, START, StateGraph
# from typing import Annotated, TypedDict
from agent_core import build_react
from evaluator import RUBRIC, THRESHOLD, evaluate, format_feedback, question_index
from langgraph.graph import END, START, MessagesState, StateGraph


class State(MessagesState):      # was: class State(TypedDict, total=False)
    attempt: int
    history: list     # [{"attempt","score","answer","critique"}]
    last: dict        # latest evaluator result


MAX_ATTEMPTS = int(os.getenv("MAX_ATTEMPTS", RUBRIC.get("max_attempts", 3)))


def init(state: State):
    return {"attempt": 0, "history": [], "last": {}}


def judge(state: State):
    res = evaluate(state["messages"])
    attempt = state["attempt"] + 1
    entry = {"attempt": attempt, "score": res["score"], "answer": res["answer"], "critique": res["critique"]}
    return {"attempt": attempt, "history": state["history"] + [entry], "last": res}


def route(state: State):
    if state["last"]["accepted"] or state["attempt"] >= MAX_ATTEMPTS:
        return "finalize"
    return "reflect"


def reflect(state: State):
    return {"messages": [HumanMessage(content=format_feedback(state["last"]), name="evaluator")]}


def finalize(state: State):
    hist = state["history"]
    best = max(hist, key=lambda h: (h["score"], h["attempt"]))
    # hide drafts and evaluator notes from the chat; keep tool calls for transparency
    start = question_index(state["messages"])
    removals = []
    for m in state["messages"][start + 1:]:
        draft = isinstance(m, AIMessage) and not m.tool_calls
        feedback = isinstance(m, HumanMessage) and m.name == "evaluator"
        if (draft or feedback) and m.id:
            removals.append(RemoveMessage(id=m.id))
    if best["score"] > THRESHOLD:
        footer = f"\n\n---\n*Evaluator score: {best['score']}/10 (attempt {best['attempt']} of {MAX_ATTEMPTS})*"
    else:
        footer = (f"\n\n---\n**Low confidence.** The best of {len(hist)} attempts scored {best['score']}/10 "
                  f"(must be > {THRESHOLD}). Evaluator's concern: {best['critique']}")
    return {"messages": removals + [AIMessage(content=best["answer"] + footer)]}


b = StateGraph(State)
b.add_node("init", init)
b.add_node("actor", build_react())          # the ReAct tool-using agent as a subgraph
b.add_node("judge", judge)
b.add_node("reflect", reflect)
b.add_node("finalize", finalize)
b.add_edge(START, "init")
b.add_edge("init", "actor")
b.add_edge("actor", "judge")
b.add_conditional_edges("judge", route, {"reflect": "reflect", "finalize": "finalize"})
b.add_edge("reflect", "actor")
b.add_edge("finalize", END)

graph = b.compile()
