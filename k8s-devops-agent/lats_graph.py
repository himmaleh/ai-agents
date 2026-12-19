import copy

import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from langgraph.graph.message import add_messages

from langchain_core.messages import AIMessage, HumanMessage, messages_from_dict, messages_to_dict
from typing import Annotated, TypedDict
from agent_core import READ_ONLY_TOOLS, build_react
from evaluator import THRESHOLD, evaluate, format_feedback, text_of
from langgraph.graph import END, START, MessagesState, StateGraph


class LATSState(MessagesState):  # was: class LATSState(TypedDict, total=False)
    question: str
    nodes: dict       # id -> node dict (JSON-serialisable)
    leaf: str
    new_ids: list
    iteration: int

C = float(os.getenv("LATS_C", "1.0"))
BRANCH = int(os.getenv("LATS_BRANCH", "2"))
MAX_ITERS = int(os.getenv("LATS_MAX_ITERS", "3"))

# Read-only on purpose: LATS re-runs branches, and write tools would repeat side effects.
actor = build_react(READ_ONLY_TOOLS, temperature=float(os.getenv("LATS_TEMP", "0.5")))


def uct(node: dict, parent_visits: int) -> float:
    if node["visits"] == 0:
        return float("inf")
    return node["value"] / node["visits"] + C * math.sqrt(math.log(max(parent_visits, 1)) / node["visits"])


def init(state: LATSState):
    q = next(text_of(m) for m in reversed(state["messages"]) if isinstance(m, HumanMessage))
    root = {"id": "root", "parent": None, "children": [], "visits": 1, "value": 0.0, "score": 0.0, "answer": ""}
    return {"question": q, "nodes": {"root": root}, "leaf": "root", "new_ids": [], "iteration": 0}


def select(state: LATSState):
    nodes, cur = state["nodes"], state["nodes"]["root"]
    while cur["children"]:
        parent = cur
        cur = max((nodes[c] for c in parent["children"]), key=lambda n: uct(n, parent["visits"]))
    return {"leaf": cur["id"], "iteration": state.get("iteration", 0) + 1}


def expand(state: LATSState):
    """Generate BRANCH candidate answers from the selected leaf and score each with the evaluator."""
    nodes = copy.deepcopy(state["nodes"])
    leaf = nodes[state["leaf"]]
    base = [HumanMessage(content=state["question"])]
    if leaf["answer"]:   # child = improvement of the leaf, guided by its reflection
        base += [AIMessage(content=leaf["answer"]), HumanMessage(content=format_feedback(leaf), name="evaluator")]
    new_ids = []
    for _ in range(BRANCH):
        out = actor.invoke({"messages": base}, {"recursion_limit": 40})["messages"]
        res = evaluate(out)
        nid = f"n{len(nodes)}"
        nodes[nid] = {"id": nid, "parent": leaf["id"], "children": [], "visits": 0, "value": 0.0,
                      "answer": res["answer"], "score": res["score"], "critique": res["critique"],
                      "fixes": res["fixes"], "findings": res["findings"], "sub_scores": res["sub_scores"],
                      "trace": messages_to_dict(out[len(base):])}
        leaf["children"].append(nid)
        new_ids.append(nid)
    return {"nodes": nodes, "new_ids": new_ids}


def backprop(state: LATSState):
    nodes = copy.deepcopy(state["nodes"])
    for nid in state["new_ids"]:
        reward = nodes[nid]["score"] / 10
        cur = nodes[nid]
        while cur:
            cur["visits"] += 1
            cur["value"] += reward
            cur = nodes.get(cur["parent"])
    return {"nodes": nodes}


def route(state: LATSState):
    scored = [n for n in state["nodes"].values() if n["id"] != "root"]
    if any(n["score"] > THRESHOLD for n in scored) or state["iteration"] >= MAX_ITERS:
        return "finalize"
    return "select"


def finalize(state: LATSState):
    scored = [n for n in state["nodes"].values() if n["id"] != "root"]
    best = max(scored, key=lambda n: n["score"])
    msgs = messages_from_dict(best["trace"])
    if best["score"] > THRESHOLD:
        footer = (f"\n\n---\n*LATS: explored {len(scored)} candidate answers over {state['iteration']} iteration(s); "
                  f"best score {best['score']}/10*")
    else:
        footer = (f"\n\n---\n**Low confidence.** Best of {len(scored)} candidates scored {best['score']}/10 "
                  f"(must be > {THRESHOLD}). Evaluator's concern: {best['critique']}")
    for m in reversed(msgs):
        if isinstance(m, AIMessage) and not m.tool_calls:
            m.content = text_of(m) + footer
            break
    else:
        msgs.append(AIMessage(content=best["answer"] + footer))
    return {"messages": msgs}


b = StateGraph(LATSState)
b.add_node("init", init)
b.add_node("select", select)
b.add_node("expand", expand)
b.add_node("backprop", backprop)
b.add_node("finalize", finalize)
b.add_edge(START, "init")
b.add_edge("init", "select")
b.add_edge("select", "expand")
b.add_edge("expand", "backprop")
b.add_conditional_edges("backprop", route, {"select": "select", "finalize": "finalize"})
b.add_edge("finalize", END)

graph = b.compile()
