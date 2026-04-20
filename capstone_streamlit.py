import os
import uuid
import re
import ast
import operator

import streamlit as st
import chromadb
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from typing import TypedDict, List

# FIX 1: load .env before anything else touches GROQ_API_KEY
load_dotenv()

st.set_page_config(
    page_title="Agentic AI Course Assistant",
    page_icon="🤖",
    layout="wide",
)

FULL_DOCUMENTS = [
    {
        "id": "doc_001",
        "topic": "LangGraph and StateGraph Overview",
        "text": (
            "LangGraph is a library built on top of LangChain that allows developers to build "
            "stateful, multi-actor AI applications using a directed graph structure. The core "
            "abstraction is the StateGraph, which models your application as a set of nodes "
            "(Python functions) connected by edges. Each node reads from and writes to a shared "
            "state object. The graph has a defined entry point and one or more END nodes. "
            "LangGraph separates routing logic from business logic: conditional edges handle "
            "routing decisions, while nodes focus purely on their specific task. The graph is "
            "compiled before execution, which validates all edges and node connections. "
            "LangGraph supports both synchronous and asynchronous execution and integrates "
            "natively with LangChain's LLM, tool, and memory abstractions. It is especially "
            "suited for agents that require loops, retries, and branching workflows."
        ),
    },
    {
        "id": "doc_002",
        "topic": "TypedDict State Design",
        "text": (
            "In LangGraph, the application state is defined as a Python TypedDict. The State "
            "class is the single source of truth — every piece of information that flows between "
            "nodes must be declared as a field in this TypedDict. Mandatory fields for a "
            "capstone agent include: question (the user's current input), messages (conversation "
            "history list), route (the routing decision string), retrieved (context chunks from "
            "ChromaDB), sources (list of document topic names), tool_result (output from any "
            "tool call), answer (the final LLM-generated response), faithfulness (float score "
            "from the eval node), and eval_retries (integer counter to prevent infinite loops). "
            "Domain-specific fields can be added freely. State must be designed BEFORE any node "
            "function is written because every node signature is def node_name(state: "
            "CapstoneState) -> dict, and every returned dict key must exist in the TypedDict. "
            "Missing fields cause KeyError at runtime."
        ),
    },
    {
        "id": "doc_003",
        "topic": "Node Functions and Their Roles",
        "text": (
            "A LangGraph node is a plain Python function that accepts the current state and "
            "returns a dictionary of updated fields. The capstone architecture requires eight "
            "nodes. The memory_node appends the new question to the messages list and applies a "
            "sliding window of the last 6 messages to prevent token overflow. The router_node "
            "calls an LLM with a carefully written prompt and returns a single routing word: "
            "'retrieve', 'tool', or 'memory_only'. The retrieval_node embeds the question using "
            "SentenceTransformer and queries ChromaDB for the top 3 most relevant chunks. The "
            "tool_node executes the chosen external tool and returns a result string. The "
            "answer_node builds the final system prompt combining retrieved context and tool "
            "results. The eval_node scores faithfulness from 0.0 to 1.0. The save_node appends "
            "the assistant answer to the conversation history. Each node must be tested in "
            "isolation before the graph is assembled."
        ),
    },
    {
        "id": "doc_004",
        "topic": "ChromaDB and RAG Setup",
        "text": (
            "ChromaDB is an open-source vector database used for Retrieval-Augmented Generation "
            "(RAG). In the capstone project, ChromaDB is used in in-memory mode, meaning no "
            "disk persistence is required. The setup process involves three steps: first, embed "
            "all knowledge base documents using SentenceTransformer('all-MiniLM-L6-v2'); "
            "second, create a ChromaDB client and a named collection using "
            "collection.add() with document texts, their embeddings, unique ids, and metadata "
            "containing the topic name; third, run a retrieval test BEFORE building the graph "
            "to verify that domain-specific queries return the correct document chunks. RAG "
            "grounds the LLM's answers in factual, retrieved context rather than its pre-trained "
            "parametric knowledge. The rubric requires a minimum of 10 documents, each covering "
            "exactly one specific topic and between 100 and 500 words. Vague documents produce "
            "vague answers — specificity is critical."
        ),
    },
    {
        "id": "doc_005",
        "topic": "MemorySaver and Conversation Memory",
        "text": (
            "LLMs are stateless by default — they have no memory between API calls. LangGraph "
            "solves this with the MemorySaver checkpointer, which persists the full graph state "
            "to an in-memory dictionary keyed by a thread_id string. When you call "
            "app.invoke(input, config={'configurable': {'thread_id': 'user_123'}}), LangGraph "
            "automatically loads the previous state for that thread_id before running the graph "
            "and saves the updated state after completion. This allows the agent to remember "
            "the user's name, previous questions, and any context established earlier in the "
            "conversation. A sliding window of the last 6 messages is applied in the "
            "memory_node to prevent token overflow on free-tier LLM APIs such as Groq. The "
            "thread_id is reset when the user clicks 'New Conversation' in the Streamlit UI, "
            "which starts a fresh memory context."
        ),
    },
    {
        "id": "doc_006",
        "topic": "Self-Reflection Eval Node and Faithfulness Scoring",
        "text": (
            "The eval_node implements a self-reflection loop where the agent evaluates the "
            "quality of its own answer before delivering it to the user. The node prompts the "
            "LLM to score faithfulness on a scale from 0.0 to 1.0, where 1.0 means the answer "
            "is entirely grounded in the retrieved context and 0.0 means the answer contains "
            "fabricated information not present in the context. If the faithfulness score is "
            "below 0.7, the graph routes back to the answer_node for a retry. The field "
            "eval_retries is incremented on each retry, and a maximum of MAX_EVAL_RETRIES=2 is "
            "enforced to prevent infinite loops. On the second retry, the answer_node receives "
            "an escalation instruction telling it to be more conservative and strictly use only "
            "the retrieved text. The faithfulness score is printed during the graph run so "
            "students can observe the RETRY vs PASS gate in the terminal output."
        ),
    },
    {
        "id": "doc_007",
        "topic": "Tool Use — Web Search, Calculator, and DateTime",
        "text": (
            "Tools extend the agent beyond what the knowledge base can answer. Three standard "
            "tools are demonstrated in the capstone course. The DateTime tool returns the "
            "current date and time using Python's datetime module — useful for questions like "
            "'what day is today'. The Calculator tool safely evaluates arithmetic expressions "
            "using Python's eval() function restricted to numeric operations — useful for "
            "questions like 'what is 15% of 3500'. The Web Search tool queries a live search "
            "engine (Tavily or DuckDuckGo) and returns current information not present in the "
            "knowledge base. The router_node decides when to call a tool based on the user's "
            "question. Tools must NEVER raise exceptions — all errors must be caught and "
            "returned as descriptive error strings because an uncaught exception in a tool "
            "crashes the entire graph execution."
        ),
    },
    {
        "id": "doc_008",
        "topic": "Conditional Edges and Graph Routing",
        "text": (
            "LangGraph uses two types of edges. Fixed edges always go from one specific node to "
            "another with no condition. Conditional edges read the current state and return a "
            "string that maps to a target node. In the capstone architecture, two conditional "
            "edge functions are required. The route_decision(state) function reads state['route'] "
            "and returns 'retrieve', 'skip', or 'tool', directing the graph to the "
            "retrieval_node, skip_retrieval_node, or tool_node respectively. The "
            "eval_decision(state) function reads state['faithfulness'] and state['eval_retries'] "
            "— if faithfulness is below 0.7 and retries are below the maximum, it returns "
            "'answer' (triggering a retry); otherwise it returns 'save'. These functions are "
            "passed to graph.add_conditional_edges(). Every possible return value of a "
            "conditional edge function must map to an existing node, or the graph will fail to "
            "compile."
        ),
    },
    {
        "id": "doc_009",
        "topic": "RAGAS Evaluation Metrics",
        "text": (
            "RAGAS (Retrieval Augmented Generation Assessment) is a framework for evaluating "
            "RAG pipelines without requiring human annotators. The capstone uses three RAGAS "
            "metrics. Faithfulness measures whether every claim in the generated answer can be "
            "inferred from the retrieved context — a score of 1.0 means fully grounded. "
            "Answer Relevancy measures how directly the answer addresses the question — "
            "off-topic or incomplete answers score lower. Context Precision measures whether "
            "the most relevant chunks were ranked highest in the retrieved results. To run "
            "RAGAS, students prepare a dataset of 5 question-answer pairs with ground_truth "
            "answers and the retrieved context chunks, then call ragas.evaluate() with the "
            "chosen metrics. Baseline scores are recorded before any tuning and reported in the "
            "written summary. If RAGAS is unavailable, manual LLM-based faithfulness scoring "
            "serves as a fallback."
        ),
    },
    {
        "id": "doc_010",
        "topic": "Streamlit Deployment and Session State",
        "text": (
            "The capstone agent is deployed as a Streamlit web application. Key implementation "
            "rules: all expensive initializations — the LLM client, SentenceTransformer "
            "embedder, ChromaDB collection, and compiled LangGraph app — must be wrapped in "
            "@st.cache_resource so they are created only once per server session and reused on "
            "every page rerun. The conversation messages list and the thread_id must both be "
            "stored in st.session_state so they persist across Streamlit reruns. A 'New "
            "Conversation' button resets both st.session_state.messages and "
            "st.session_state.thread_id to start a fresh memory context. The sidebar displays "
            "the domain description, the list of topics the agent covers, and the new "
            "conversation button. The app is launched with 'streamlit run capstone_streamlit.py' "
            "from the terminal. On Windows systems, the open() call when writing the Streamlit "
            "file must include encoding='utf-8' to avoid encoding errors."
        ),
    },
]


@st.cache_resource
def load_resources():
    # FIX 2: correct model ID + explicit api_key
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    llm = ChatGroq(
        model="llama-3.1-8b-instant",
        temperature=0,
        api_key=os.getenv("GROQ_API_KEY"),
    )

    chroma_client = chromadb.Client()
    collection = chroma_client.create_collection("agentic_ai_course_st")
    texts = [d["text"] for d in FULL_DOCUMENTS]
    ids = [d["id"] for d in FULL_DOCUMENTS]
    metadatas = [{"topic": d["topic"]} for d in FULL_DOCUMENTS]
    embeddings = embedder.encode(texts).tolist()
    collection.add(documents=texts, embeddings=embeddings, ids=ids, metadatas=metadatas)

    MAX_EVAL_RETRIES = 2
    SAFE_OPS = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
        ast.Mod: operator.mod,
        ast.USub: operator.neg,
    }

    def _safe_eval(node):
        if isinstance(node, ast.Num):
            return node.n
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp):
            op = SAFE_OPS.get(type(node.op))
            if op is None:
                raise ValueError(f"Unsupported op: {type(node.op).__name__}")
            return op(_safe_eval(node.left), _safe_eval(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -_safe_eval(node.operand)
        raise ValueError(f"Unsupported: {type(node).__name__}")

    def _extract_expression(q):
        pct = re.search(r"([\d.]+)\s*%\s*of\s*([\d.]+)", q, re.IGNORECASE)
        if pct:
            return f"({pct.group(1)} / 100) * {pct.group(2)}"
        m = re.search(r"[\d\s\+\-\*/\^\(\)\.]+", q)
        return m.group(0).strip() if m else ""

    class CapstoneState(TypedDict):
        question: str
        messages: List[dict]
        route: str
        retrieved: str
        sources: List[str]
        tool_result: str
        answer: str
        faithfulness: float
        eval_retries: int
        expression: str

    def memory_node(state):
        msgs = state.get("messages", [])
        msgs.append({"role": "user", "content": state["question"]})
        return {"messages": msgs[-6:], "eval_retries": 0, "faithfulness": 1.0}

    def router_node(state):
        prompt = (
            f"Route this question to: retrieve, tool, or memory_only.\n"
            f"- retrieve   : Agentic AI course concepts (LangGraph, ChromaDB, RAGAS, nodes, memory, deployment)\n"
            f"- tool       : arithmetic / math / percentage calculation\n"
            f"- memory_only: greetings or small talk\n\n"
            f"Question: {state['question']}\nReply ONE word only."
        )
        resp = llm.invoke(prompt).content.strip().lower()
        route = next((o for o in ["retrieve", "tool", "memory_only"] if o in resp), "retrieve")
        return {"route": route}

    def retrieval_node(state):
        emb = embedder.encode([state["question"]]).tolist()
        res = collection.query(query_embeddings=emb, n_results=3)
        topics = [m["topic"] for m in res["metadatas"][0]]
        context = "\n\n".join(f"[{t}]\n{c}" for t, c in zip(topics, res["documents"][0]))
        return {"retrieved": context, "sources": topics}

    def skip_retrieval_node(state):
        return {"retrieved": "", "sources": []}

    def tool_node(state):
        expr = _extract_expression(state["question"])
        if not expr:
            return {"tool_result": "Could not extract a valid arithmetic expression.", "expression": ""}
        try:
            r = _safe_eval(ast.parse(expr, mode="eval").body)
            r_str = f"{r:.6f}".rstrip("0").rstrip(".") if isinstance(r, float) else str(r)
            return {"tool_result": f"Calculator result: {expr} = {r_str}", "expression": expr}
        except Exception as e:
            return {"tool_result": f"Calculator error: {e}", "expression": expr}

    def answer_node(state):
        retries = state.get("eval_retries", 0)
        esc = (
            f"\n⚠️ Retry {retries}: use ONLY retrieved context, no extrapolation."
            if retries > 0
            else ""
        )
        system_prompt = (
            f"You are the Agentic AI Course Assistant for Dr. Kanthi Kiran Sirra's course.\n"
            f"Answer ONLY from the retrieved context. If unavailable, say you don't have it in course notes.{esc}\n\n"
            f"CONTEXT:\n{state.get('retrieved', '')}\n\n"
            f"CALCULATOR RESULT: {state.get('tool_result', 'N/A')}"
        )
        hist = "\n".join(
            f"{m['role'].capitalize()}: {m['content']}" for m in state.get("messages", [])[-4:]
        )
        answer = llm.invoke(f"{system_prompt}\n\nConversation:\n{hist}\n\nAnswer now:").content.strip()
        return {"answer": answer}

    def eval_node(state):
        if not state.get("retrieved"):
            return {"faithfulness": 1.0}
        p = (
            f"Score faithfulness 0.0-1.0. Does ANSWER use ONLY info from CONTEXT?\n"
            f"CONTEXT: {state['retrieved']}\nANSWER: {state['answer']}\nReply with a single float only."
        )
        try:
            raw = llm.invoke(p).content.strip()
            score = max(0.0, min(1.0, float(re.search(r"\d+\.?\d*", raw).group())))
        except Exception:
            score = 1.0
        return {"faithfulness": score, "eval_retries": state.get("eval_retries", 0) + 1}

    def save_node(state):
        msgs = state.get("messages", [])
        msgs.append({"role": "assistant", "content": state["answer"]})
        return {"messages": msgs}

    def route_decision(state):
        r = state.get("route", "retrieve")
        return "tool" if r == "tool" else ("skip" if r == "memory_only" else "retrieve")

    def eval_decision(state):
        return (
            "answer"
            if state.get("faithfulness", 1.0) < 0.7 and state.get("eval_retries", 0) < MAX_EVAL_RETRIES
            else "save"
        )

    g = StateGraph(CapstoneState)
    for name, fn in [
        ("memory", memory_node),
        ("router", router_node),
        ("retrieve", retrieval_node),
        ("skip", skip_retrieval_node),
        ("tool", tool_node),
        ("answer", answer_node),
        ("eval", eval_node),
        ("save", save_node),
    ]:
        g.add_node(name, fn)

    g.set_entry_point("memory")
    g.add_edge("memory", "router")
    g.add_edge("retrieve", "answer")
    g.add_edge("skip", "answer")
    g.add_edge("tool", "answer")
    g.add_edge("answer", "eval")
    g.add_edge("save", END)
    g.add_conditional_edges("router", route_decision, {"retrieve": "retrieve", "skip": "skip", "tool": "tool"})
    g.add_conditional_edges("eval", eval_decision, {"answer": "answer", "save": "save"})

    compiled_app = g.compile(checkpointer=MemorySaver())
    return embedder, collection, llm, compiled_app


# ── Load all resources ────────────────────────────────────────
embedder, collection, llm, compiled_app = load_resources()

# ── Session state ─────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

# ── Sidebar ───────────────────────────────────────────────────
with st.sidebar:
    st.title("🤖 Course Assistant")
    st.markdown("**Agentic AI Hands-On Course**")
    st.markdown("*Dr. Kanthi Kiran Sirra — 2026*")
    st.divider()
    st.markdown("**Topics Covered:**")
    for t in [
        "LangGraph & StateGraph",
        "TypedDict State Design",
        "Node Functions",
        "ChromaDB & RAG",
        "MemorySaver & Memory",
        "Self-Reflection Eval Node",
        "Tool Use & Calculator",
        "Conditional Edges",
        "RAGAS Evaluation",
        "Streamlit Deployment",
    ]:
        st.markdown(f"• {t}")
    st.divider()
    if st.button("🔄 New Conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.thread_id = str(uuid.uuid4())
        st.rerun()
    st.caption(f"Session: `{st.session_state.thread_id[:8]}...`")

# ── Main UI ───────────────────────────────────────────────────
st.title("🎓 Agentic AI Course Assistant")
st.caption("Ask me anything about the course — LangGraph, RAG, RAGAS, tools, deployment, and more.")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Ask a course question or try a calculation like '67% of 4981'..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            config = {"configurable": {"thread_id": st.session_state.thread_id}}
            result = compiled_app.invoke(
                {
                    "question": prompt,
                    "messages": st.session_state.messages[:-1],
                    "tool_result": "",
                    "retrieved": "",
                    "sources": [],
                    "answer": "",
                    "faithfulness": 1.0,
                    "eval_retries": 0,
                    "route": "",
                    "expression": "",
                },
                config=config,
            )
        answer = result.get("answer", "Sorry, I could not generate a response.")
        st.markdown(answer)

        with st.expander("🔍 Agent trace", expanded=False):
            st.write(f"**Route:** `{result.get('route')}`")
            st.write(f"**Faithfulness:** `{result.get('faithfulness', 1.0):.2f}`")
            if result.get("sources"):
                st.write(f"**Sources:** {result.get('sources')}")
            if result.get("tool_result"):
                st.write(f"**Calculator:** {result.get('tool_result')}")

    st.session_state.messages.append({"role": "assistant", "content": answer})