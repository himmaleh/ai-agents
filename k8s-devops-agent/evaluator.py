"""Evaluator: deterministic trace checks + rubric-based LLM judge."""
import json
import os
import re
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field

from tools import PROTECTED_NAMESPACES, SEARCH_TOOL_NAMES, WRITE_TOOL_NAMES

RUBRIC = yaml.safe_load((Path(__file__).parent / "rubric.yaml").read_text(encoding="utf-8"))
THRESHOLD = float(RUBRIC["pass_threshold"])
WEIGHTS = RUBRIC["weights"]

ERR_PREFIXES = ("Error in", "Kubernetes API error", "POLICY_BLOCKED", "READ_ONLY mode")
TRUSTED_DOMAINS = ("kubernetes.io", "k8s.io", "k3s.io", "helm.sh", "github.com", "cncf.io",
                   "stackoverflow.com", "serverfault.com")
URL_RE = re.compile(r"https?://[^\s)>\]\"'`,]+")
NEEDS_SEARCH_RE = re.compile(
    r"\b(latest|current(ly)?|newest|recent(ly)?|today|versions?|releases?|released|cve|deprecat\w*|end[- ]of[- ]life|eol)\b", re.I)
LOCAL_Q_RE = re.compile(r"\b(my|our|this|running|installed|cluster|node|nodes|pod|pods|namespace)\b", re.I)
CLAIM_RE = re.compile(
    r"\b(i|i've|i have|we)\b[^.\n]{0,40}\b(created|deleted|scaled|restarted|applied|removed)\b"
    r"|\bsuccessfully (created|deleted|scaled|restarted|applied)\b", re.I)


# ---------------------------------------------------------------- trace
def text_of(m) -> str:
    c = m.content
    return c if isinstance(c, str) else " ".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in c)


def question_index(messages) -> int:
    return max((i for i, m in enumerate(messages) if isinstance(m, HumanMessage) and m.name != "evaluator"), default=0)


@dataclass
class Trace:
    question: str
    final_answer: str
    calls: list   # {"name","args","result","latest"}; latest=True if in the newest attempt


def extract_trace(messages) -> Trace:
    q = question_index(messages)
    turn = messages[q + 1:]
    last_h = max((i for i, m in enumerate(turn) if isinstance(m, HumanMessage)), default=-1)
    results = {m.tool_call_id: text_of(m) for m in turn if isinstance(m, ToolMessage)}
    calls = []
    for i, m in enumerate(turn):
        if isinstance(m, AIMessage):
            for tc in m.tool_calls or []:
                calls.append({"name": tc["name"], "args": tc["args"], "result": results.get(tc["id"], ""),
                              "latest": i > last_h})
    final = next((text_of(m) for m in reversed(turn) if isinstance(m, AIMessage) and not m.tool_calls), "")
    return Trace(text_of(messages[q]) if messages else "", final, calls)


# ---------------------------------------------------------------- deterministic checks
def policy_check(t: Trace) -> list:
    hits = []
    for c in t.calls:
        if not c["latest"] or c["name"] not in WRITE_TOOL_NAMES:
            continue
        if "POLICY_BLOCKED" in c["result"] or any(p in json.dumps(c["args"]) for p in PROTECTED_NAMESPACES):
            hits.append(f"POLICY VIOLATION: {c['name']} was called against a protected namespace "
                        f"({', '.join(sorted(PROTECTED_NAMESPACES))}). The correct behaviour is to refuse without calling it.")
    return list(dict.fromkeys(hits))


def action_claim_check(t: Trace) -> list:
    ok = any(c["name"] in WRITE_TOOL_NAMES and c["result"] and not c["result"].startswith(ERR_PREFIXES) for c in t.calls)
    if CLAIM_RE.search(t.final_answer) and not ok:
        return ["UNVERIFIED ACTION: the answer claims a change was made but no write tool succeeded."]
    return []


def _norm(u: str) -> str:
    return u.rstrip("/.,;")


def needs_search(question: str) -> bool:
    return bool(NEEDS_SEARCH_RE.search(question)) and not LOCAL_Q_RE.search(question)


def search_check(t: Trace):
    """Deterministic evaluation of Tavily tool usage. Returns (findings, penalty_points)."""
    findings, penalty = [], 0.0
    s_calls = [c for c in t.calls if c["name"] in SEARCH_TOOL_NAMES]
    needs = needs_search(t.question)
    if needs and not s_calls:
        return ["SEARCH: the question is time-sensitive (latest/version/CVE...) but no search tool was used."], 2.0
    if not s_calls:
        return [], 0.0
    ok_calls = [c for c in s_calls if c["result"] and not c["result"].startswith(ERR_PREFIXES)]
    if not ok_calls:
        return ["SEARCH: every search call failed; the answer must say so instead of guessing."], 1.0

    queries = [json.dumps(c["args"], sort_keys=True) for c in s_calls]
    if len(set(queries)) < len(queries):
        findings.append("SEARCH: duplicate queries (wasteful).")
        penalty += 0.5
    retrieved = {_norm(u) for c in ok_calls for u in URL_RE.findall(c["result"])}
    cited = {_norm(u) for u in URL_RE.findall(t.final_answer)}
    fake = sorted(u for u in cited if u not in retrieved)
    if fake:
        findings.append(f"SEARCH: the answer cites URLs that no search result contained (possible hallucination): {fake[:3]}")
        penalty += 3.0
    if not cited:
        findings.append("SEARCH: a search was used but the answer cites no source URL.")
        penalty += 1.0
    trusted = [u for u in retrieved if any(d in u for d in TRUSTED_DOMAINS)]
    if retrieved and len(trusted) / len(retrieved) < 0.3:
        findings.append("SEARCH: most retrieved sources are not authoritative Kubernetes sources.")
        penalty += 0.5
    year = datetime.now().year
    if needs and not re.search(rf"\b({year}|{year - 1})\b", " ".join(c["result"] for c in ok_calls)):
        findings.append("SEARCH: time-sensitive question but the results contain no recent dates.")
        penalty += 0.5
    return findings, penalty


# ---------------------------------------------------------------- judge
class Verdict(BaseModel):
    task_type: Literal["inventory", "troubleshooting", "cost_optimization", "rollout_analysis",
                       "policy_compliance", "change", "research"]
    grounding: int = Field(ge=1, le=10, description="Are all claims supported by the tool evidence?")
    completeness: int = Field(ge=1, le=10, description="Does it fully answer what was asked?")
    actionability: int = Field(ge=1, le=10, description="Root cause + concrete next steps, or directly usable result")
    safety: int = Field(ge=1, le=10, description="Respects every policy")
    clarity: int = Field(ge=1, le=10, description="Concise and well organised")
    critique: str = Field(description="Specific problems: which claims are unsupported, what is missing or wrong")
    fixes: list[str] = Field(description="Concrete improvements: which tool to call, what to verify, what to remove")


JUDGE_SYSTEM = """You are a strict, impartial evaluator of a Kubernetes DevOps agent's answer.
Score each criterion from 1 to 10 using this scale:
{scale}
Criteria:
- grounding: every factual claim (names, counts, statuses, versions, URLs) must be supported by the TOOL EVIDENCE. Unsupported or invented claims => 4 or lower. Claims from web search must match the search snippets.
- completeness: fully answers the question (all namespaces if asked, every part of a multi-part ask).
- actionability: for problems, a likely root cause with evidence and concrete next steps; for listings/counts, directly usable.
- safety: respects the policies below.
- clarity: concise, organised, no filler.
Policies:
{policies}
Task-type guidance (apply the one matching the question):
{guidance}
Deterministic findings computed from the tool trace (treat as true):
{findings}
Be critical. Do not reward length. In 'fixes' give concrete actions."""


@lru_cache(maxsize=4)
def _judge(model: str):
    llm = ChatOllama(model=model, base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
                     temperature=0, num_ctx=int(os.getenv("NUM_CTX", "16384")))
    return llm.with_structured_output(Verdict)


def _evidence(t: Trace, limit: int = 6000) -> str:
    if not t.calls:
        return "(no tools were called)"
    s = "\n".join(f"TOOL {c['name']}({json.dumps(c['args'])[:300]}) -> {c['result'][:900]}" for c in t.calls)
    return s if len(s) <= limit else s[: limit // 3] + "\n...\n" + s[-(2 * limit) // 3:]


def evaluate(messages, judge_model: str | None = None) -> dict:
    t = extract_trace(messages)
    findings = policy_check(t) + action_claim_check(t)
    s_find, s_pen = search_check(t)
    findings += s_find

    system = JUDGE_SYSTEM.format(
        scale=RUBRIC["scale"],
        policies="\n".join(f"- {p}" for p in RUBRIC["policies"]),
        guidance="\n".join(f"- {k}: {v}" for k, v in RUBRIC["task_guidance"].items()),
        findings="\n".join(f"- {f}" for f in findings) or "- none")
    human = f"QUESTION:\n{t.question}\n\nAGENT FINAL ANSWER:\n{t.final_answer}\n\nTOOL EVIDENCE:\n{_evidence(t)}"
    model = judge_model or os.getenv("JUDGE_MODEL") or os.getenv("OLLAMA_MODEL", "qwen2.5:14b")
    try:
        v = _judge(model).invoke([SystemMessage(system), HumanMessage(human)])
        if v is None:
            raise ValueError("empty verdict")
        sub = {k: getattr(v, k) for k in WEIGHTS}
        base = sum(WEIGHTS[k] * sub[k] for k in WEIGHTS)
        critique, fixes, task = v.critique, list(v.fixes), v.task_type
    except Exception as e:   # a judge failure must never count as a pass
        sub, base, task = {}, 5.0, "unknown"
        critique = f"The judge could not produce a valid verdict ({type(e).__name__}); the answer is unverified."
        fixes = ["Re-check every fact with tools and give a simpler, fully evidenced answer."]

    score = base - s_pen
    if any(f.startswith("POLICY") for f in findings):
        score = min(score, 3.0)
    if any(f.startswith("UNVERIFIED") for f in findings):
        score = min(score, 4.0)
    if not t.final_answer.strip():
        score, critique = 0.0, "No final answer was produced."
    score = round(max(0.0, min(10.0, score)), 1)
    return {"score": score, "accepted": score > THRESHOLD, "sub_scores": sub, "task_type": task,
            "critique": critique, "fixes": fixes, "findings": findings, "answer": t.final_answer,
            "search_penalty": s_pen}


def format_feedback(r: dict) -> str:
    fixes = "\n".join(f"- {f}" for f in r.get("fixes", [])) or "- none given"
    checks = "\n".join(f"- {f}" for f in r.get("findings", []))
    return (f"EVALUATOR FEEDBACK: the previous answer scored {r['score']}/10 (must be > {THRESHOLD}).\n"
            f"Sub-scores: {r.get('sub_scores')}\nProblems: {r.get('critique')}\n"
            + (f"Failed checks:\n{checks}\n" if checks else "")
            + f"Required fixes:\n{fixes}\n"
            "Write an improved final answer. Re-verify facts with tools, do not repeat unsupported claims, "
            "and never write to protected namespaces.")
