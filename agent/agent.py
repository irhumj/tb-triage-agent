"""
agent/agent.py - the TB triage agent: an LLM that uses our MCP tools.

Two interchangeable LLM providers (same tools, same rules, same checks):
    groq    - free tier, open models (e.g. Llama), OpenAI-compatible API.  Needs GROQ_API_KEY.
    gemini  - Google Gemini.                                              Needs GEMINI_API_KEY.
Choose with LLM_PROVIDER=groq|gemini (default: groq if GROQ_API_KEY is set, else gemini)
and pick the model with LLM_MODEL (see --list-models).

How one request flows:
  1. Start the MCP server (mcp_server/server.py) and ask it which tools it has.
  2. Describe those tools to the LLM, together with rules (the system instruction).
  3. Loop: the LLM either asks for a tool call, or writes its final explanation.
     Every tool call is executed by the MCP server, never by the LLM itself.
  4. CODE, not the LLM, builds the decision block from screen_xray's own output,
     so the LLM cannot change the decision, the probability or the warning.
  5. CODE checks that every WHO page the LLM cites was actually retrieved.
  6. If the LLM is unavailable (no key, quota, overload), the result still has the
     model's decision and the WHO passages, plus the reason there is no explanation.

Usage (from the project folder):
    python agent/agent.py samples/internal_test_1_tb0608.png
    python agent/agent.py samples/x.png "Patient is HIV positive. What does WHO recommend?"
    python agent/agent.py --ask "How is TB spread?"   # a TB question, no X-ray needed
    python agent/agent.py samples/x.png --no-llm      # tools only, no API key needed
    python agent/agent.py --list-models               # models available to your key
"""

import asyncio
import json
import os
import re
import sys
import time

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SERVER = os.path.join(ROOT, "mcp_server", "server.py")
MAX_STEPS = 6
MAX_SEARCHES = 3        # search_guidelines calls per request (keeps the request under Groq's free-tier size limit)
MAX_K = 3               # passages per search
LLM_FIELDS = ("source_short", "section", "pdf_page", "text")   # what the LLM needs to see from a passage
GROQ_URL = "https://api.groq.com/openai/v1"
DEFAULT_MODELS = {"groq": "llama-3.3-70b-versatile", "gemini": "gemini-3.5-flash"}
DEFAULT_QUESTION = "Screen this chest X-ray for TB and explain the result."
FALLBACK_QUERY = {                      # used only when the LLM is unavailable
    "TB likely": "positive screening test confirmatory tests diagnostic evaluation",
    "refer": "triage test abnormal further diagnostic evaluation chest radiograph reader",
    "TB unlikely": "negative triage test normal chest radiograph screening",
}

SYSTEM = """You are the explanation layer of a tuberculosis (TB) chest X-ray triage research prototype.
Rules:
1. Always call screen_xray first, with the image path you are given.
2. The 'decision' returned by screen_xray is final. Never change it, soften it or contradict it.
   Do not interpret the X-ray yourself; you cannot see it. Describe the result as the model's
   assessment (e.g. "the screening model flagged this X-ray"), never as findings visible on the image.
3. Then call search_guidelines with a short query that fits the decision AND the user's question
   (for example, a question about treatment needs a treatment query). You may search twice if needed.
4. Write at most 150 words for a health worker: what the decision means, the next step, and an answer
   to the user's question. Support guidance claims ONLY with the returned passages, staying close to
   their wording (do not add words such as "promptly" or "urgently" that the passage does not use).
   Cite each claim as (source_short, section, p. pdf_page), e.g. (WHO Module 4, 2.1 Treatment ..., p. 12).
   If no passage supports a point, say the guidance was not found.
5. Treatment questions: summarise only what the retrieved passages say, and add that treatment is decided
   by a clinician after TB is confirmed by testing. Never give a treatment plan, drug doses or a diagnosis
   for this person. Do not add test names, drugs or other details that are not in the tool results or
   the passages. Do not repeat the validation warning; it is shown separately.
6. Cite only in the plain form above. No other citation markers or footnotes."""


SYSTEM_QA = """You answer questions about tuberculosis (TB) for health workers and the public, as part of a
research prototype. You have one tool, search_guidelines, which searches WHO TB guidelines.
Rules:
1. If the question is not about TB, say in one sentence that you only answer TB questions. Do not search.
2. Otherwise call search_guidelines with a short, specific query. Search again with different words
   (up to 3 searches) if the first passages do not answer the question.
3. Answer in at most 180 words, ONLY from the returned passages, staying close to their wording.
   Cite each claim as (source_short, section, p. pdf_page). If the passages do not answer the question,
   say that the indexed WHO guidelines do not cover it and suggest asking a clinician. Never fill gaps
   from your own knowledge.
4. Never give a diagnosis, a personal treatment plan or drug doses for a specific person. For questions
   about a specific person, give the general WHO guidance and say a clinician must decide.
5. If the question mentions danger signs such as coughing blood, severe breathlessness or chest pain,
   start by advising urgent medical care.
6. Cite only in the plain form above. No other citation markers or footnotes."""


def provider():
    p = os.environ.get("LLM_PROVIDER", "").lower()
    if p in ("groq", "gemini"):
        return p
    return "groq" if os.environ.get("GROQ_API_KEY") else "gemini"


def model_name(p=None):
    p = p or provider()
    legacy = os.environ.get("GEMINI_MODEL") if p == "gemini" else None
    return os.environ.get("LLM_MODEL") or legacy or DEFAULT_MODELS[p]


def llm_available():
    return bool(os.environ.get("GROQ_API_KEY" if provider() == "groq" else "GEMINI_API_KEY"))


MODEL = model_name()      # shown by the web app


# ---------- talking to the MCP server ----------

def tool_result_json(result):
    """MCP returns content blocks; our tools return JSON text. Turn it back into Python data."""
    texts = [c.text for c in result.content if getattr(c, "text", None)]
    if not texts:
        return {"error": "empty tool result"}
    parsed = [json.loads(t) if t.strip()[:1] in "[{" else t for t in texts]
    return parsed[0] if len(parsed) == 1 else parsed


def schema(t):
    # MCP SDK 2.x calls it input_schema; 1.x called it inputSchema
    return getattr(t, "input_schema", None) or getattr(t, "inputSchema", None) or {"type": "object"}


class Run:
    """Everything one request collects, whichever LLM drives it."""

    def __init__(self, session):
        self.session, self.screen, self.passages, self.trace = session, None, [], []
        self.searches, self.seen = 0, set()

    async def call(self, name, args, step, by=None):
        args = dict(args or {})
        if name == "search_guidelines":
            if self.searches >= MAX_SEARCHES:          # stop the LLM from piling up passages
                self.trace.append({"step": step, "tool": name, "args": args, "skipped": "search limit"})
                return {"note": f"Search limit reached ({MAX_SEARCHES} searches). "
                                "Answer now, using only the passages you already received."}
            self.searches += 1
            try:
                args["k"] = max(1, min(int(args.get("k", MAX_K)), MAX_K))
            except (TypeError, ValueError):
                args["k"] = MAX_K
        result = tool_result_json(await self.session.call_tool(name, args))
        self.trace.append({"step": step, "tool": name, "args": args, **({"by": by} if by else {})})
        if name == "screen_xray" and isinstance(result, dict) and "decision" in result:
            self.screen = result
        if name == "search_guidelines" and isinstance(result, list):
            new = []
            for h in result:
                if not (isinstance(h, dict) and "pdf_page" in h):
                    continue
                key = (h.get("module"), h["pdf_page"], (h.get("text") or "")[:80])
                if key not in self.seen:               # the same passage is sent to the LLM only once
                    self.seen.add(key)
                    self.passages.append(h)
                    new.append(h)
            if not new:
                return {"note": "No new passages: these were already returned. Answer from what you have."}
            return [{f: h[f] for f in LLM_FIELDS if f in h} for h in new]
        return result


# ---------- LLM provider 1: Groq (OpenAI-compatible chat completions) ----------

async def loop_openai_compatible(run, mcp_tools, user_text, system):
    from openai import OpenAI
    client = OpenAI(base_url=os.environ.get("OPENAI_BASE_URL", GROQ_URL),
                    api_key=os.environ["GROQ_API_KEY"], max_retries=3)       # retries 429 / 5xx itself
    tools = [{"type": "function", "function": {"name": t.name, "description": t.description or "",
                                               "parameters": schema(t)}} for t in mcp_tools]
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user_text}]
    for step in range(1, MAX_STEPS + 1):
        resp = client.chat.completions.create(model=model_name("groq"), messages=messages, tools=tools,
                                              tool_choice="auto", temperature=0)
        msg = resp.choices[0].message
        if not msg.tool_calls:                         # no tool request = final answer
            return msg.content or ""
        messages.append({"role": "assistant", "content": msg.content or "",
                         "tool_calls": [{"id": tc.id, "type": "function",
                                         "function": {"name": tc.function.name,
                                                      "arguments": tc.function.arguments}}
                                        for tc in msg.tool_calls]})
        for tc in msg.tool_calls:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            result = await run.call(tc.function.name, args, step)
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": json.dumps(result)})
    return ""


# ---------- LLM provider 2: Gemini ----------

def gemini_generate(client, contents, config, attempts=3):
    """Gemini sometimes answers 503 'high demand'. Wait and retry those; give up on anything else."""
    from google.genai import errors
    for i in range(attempts):
        try:
            return client.models.generate_content(model=model_name("gemini"), contents=contents, config=config)
        except errors.ServerError:                     # 5xx: temporary problem on Google's side
            if i == attempts - 1:
                raise
            time.sleep(2 * 2 ** i)                     # 2 s, then 4 s


async def loop_gemini(run, mcp_tools, user_text, system):
    from google import genai
    from google.genai import types
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    tools = [types.Tool(function_declarations=[types.FunctionDeclaration(
        name=t.name, description=t.description or "", parameters_json_schema=schema(t)) for t in mcp_tools])]
    config = types.GenerateContentConfig(
        system_instruction=system, tools=tools, temperature=0,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True))
    contents = [types.Content(role="user", parts=[types.Part(text=user_text)])]
    for step in range(1, MAX_STEPS + 1):
        resp = gemini_generate(client, contents, config)
        calls = resp.function_calls or []
        if not calls:
            return resp.text or ""
        contents.append(resp.candidates[0].content)    # keep the tool request in history
        replies = []
        for fc in calls:
            result = await run.call(fc.name, dict(fc.args or {}), step)
            replies.append(types.Part.from_function_response(name=fc.name, response={"result": result}))
        contents.append(types.Content(role="user", parts=replies))
    return ""


# ---------- checks done by code, not by the LLM ----------

def decision_block(screen):
    return (
        "=" * 70 + "\n"
        f"DECISION (from the frozen model, not the LLM): {screen['decision'].upper()}\n"
        f"Calibrated TB probability: {screen['tb_probability']:.1%}\n"
        f"Next step: {screen['next_step']}\n"
        f"WARNING: {screen['validation_warning']}\n"
        + "=" * 70
    )


def clean_answer(text):
    """Some models add their own citation markers, e.g. 【1†section=...】. Remove them."""
    text = re.sub(r"【[^】]*】", "", text or "")
    return re.sub(r"[ \t]+([.,;])", r"\1", text).strip()


def citation_check(text, passages):
    """Every page the LLM cites must be one it actually received from search_guidelines.

    "(WHO Module 4, ..., p. 12)" must match a retrieved Module 4 passage on page 12;
    a bare "p. 12" must match a retrieved passage on page 12 in any module.
    """
    got = {(h.get("module"), h["pdf_page"]) for h in passages}
    pages = {h["pdf_page"] for h in passages}
    cited, bad = [], []
    for m in re.finditer(r"(?:Module\s*(\d)[^()]*?)?\bp(?:age|\.)\s*(\d+)", text, flags=re.I):
        module, page = (int(m.group(1)) if m.group(1) else None), int(m.group(2))
        cited.append(f"Module {module}, p. {page}" if module else f"p. {page}")
        ok = (module, page) in got if module else page in pages
        if module and not ok and all(h.get("module") is None for h in passages):
            ok = page in pages                                   # old index without module labels
        if not ok:
            bad.append(cited[-1])
    return {"cited": cited, "retrieved_pages": sorted(pages),
            "unsupported_citations": bad, "grounded": not bad}


# ---------- one request ----------

async def triage(image_path, question, use_llm=True):
    """Run one request and RETURN the result (the CLI and the web app both use this).

    image_path given -> X-ray triage (screen, then explain with WHO guidance).
    image_path None  -> TB question only, answered from the WHO guidelines.
    """
    qa = image_path is None
    params = StdioServerParameters(command=sys.executable, args=[SERVER])
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            mcp_tools = (await session.list_tools()).tools
            if qa:                                         # no image: the LLM may only search
                mcp_tools = [t for t in mcp_tools if t.name != "screen_xray"]
            run, answer, llm_error = Run(session), "", None
            p = provider()

            if use_llm:
                user_text = f"Question: {question}" if qa else f"Image path: {image_path}\nQuestion: {question}"
                try:
                    loop = loop_openai_compatible if p == "groq" else loop_gemini
                    answer = await loop(run, mcp_tools, user_text, SYSTEM_QA if qa else SYSTEM)
                except Exception as e:                     # quota, key, overload, network...
                    llm_error = f"{type(e).__name__}: {str(e)[:300]}"
                    answer = ""

            if not qa and run.screen is None:              # no LLM, or it never screened
                result = await run.call("screen_xray", {"image_path": image_path}, 0, by="code")
                if run.screen is None:
                    return {"error": result.get("error", "Could not screen this image.")
                            if isinstance(result, dict) else "Could not screen this image."}
            if not run.passages and not (qa and answer):   # make sure guidance is shown
                if qa:
                    q = question
                else:
                    q = FALLBACK_QUERY.get(run.screen["decision"], "chest radiography screening")
                    if question and question != DEFAULT_QUESTION:
                        q += " " + question
                await run.call("search_guidelines", {"query": q}, 0, by="code")

            answer = clean_answer(answer)
            return {"mode": "question" if qa else "xray", "screen": run.screen, "answer": answer.strip(),
                    "passages": run.passages, "trace": run.trace,
                    "citations": citation_check(answer, run.passages) if answer and run.passages else None,
                    "llm_used": bool(answer), "llm_error": llm_error,
                    "provider": p if use_llm else None, "model": model_name(p) if use_llm else None}


def print_result(r):
    if "error" in r:
        return print("Tool error:", r["error"])
    if r["screen"]:
        print(decision_block(r["screen"]))
    if r["answer"]:
        print(f"\nEXPLANATION ({r['provider']}: {r['model']}, grounded in retrieved WHO passages):\n" + r["answer"])
    else:
        print("\nNo LLM explanation" + (f" ({r['llm_error']})" if r["llm_error"] else "") + ". WHO passages:")
        for h in r["passages"]:
            print(f"- {h.get('source_short', 'WHO')}, {h['section']} (p. {h['pdf_page']}): {h['text'][:160]}...")
    print("\nTOOL CALLS:", " -> ".join(t["tool"] + (" (code)" if t.get("by") else "") for t in r["trace"]))
    if r["citations"]:
        c = r["citations"]
        print("CITATION CHECK:", "all citations retrieved" if c["grounded"]
              else f"UNSUPPORTED pages {c['unsupported_citations']}")


def list_models():
    if provider() == "groq":
        from openai import OpenAI
        client = OpenAI(base_url=os.environ.get("OPENAI_BASE_URL", GROQ_URL), api_key=os.environ["GROQ_API_KEY"])
        for m in client.models.list().data:
            print(m.id)
    else:
        from google import genai
        client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
        for m in client.models.list():
            if "generateContent" in (m.supported_actions or []):
                print(m.name)


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--list-models" in args:
        list_models(); sys.exit()
    use_llm = "--no-llm" not in args
    args = [a for a in args if a != "--no-llm"]
    if not args:
        sys.exit(__doc__)
    if use_llm and not llm_available():
        key = "GROQ_API_KEY" if provider() == "groq" else "GEMINI_API_KEY"
        sys.exit(f"Set {key} first, or run with --no-llm.")
    if args[0] == "--ask":                             # a TB question without an X-ray
        print_result(asyncio.run(triage(None, " ".join(args[1:]), use_llm)))
    else:
        image = os.path.abspath(args[0])
        question = args[1] if len(args) > 1 else DEFAULT_QUESTION
        print_result(asyncio.run(triage(image, question, use_llm)))
