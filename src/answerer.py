# Answer generation with retries, usage tracking, and optional OpenAI-compatible fallback.  
import os, json, time
from pathlib import Path
from google import genai
from src.cost_tracker import calculate_cost_usd, log_usage #getting cost calculation and logging functions from the cost_tracker module

REFUSAL = "I don't know based on the provided documents."
ROOT = Path(__file__).resolve().parents[1]

#function to read a usage field from SDK objects or dictionaries, tolerating SDK versions.
def _usage_value(usage, *names):
    """Read a usage field from SDK objects or dictionaries, tolerating SDK versions."""
    if usage is None:
        return 0
    for name in names:
        value = usage.get(name) if isinstance(usage, dict) else getattr(usage, name, None)
        if value is not None:
            try:
                return int(value)
            except (TypeError, ValueError):
                pass
    return 0

#function to generate an answer using the Gemini API, constructing a prompt with the question and retrieved evidence, and specifying a JSON schema for the expected response.
def _gemini_answer(question, retrieved):
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("GEMINI_API_KEY is missing.")
    model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    client = genai.Client(api_key=key)
    evidence = "\n\n".join(
        f"[source={c['source']} chunk_id={c['chunk_id']}]\n{c['text']}"
        for c in retrieved
    )
    prompt = f"""Answer ONLY from evidence. Cite every factual claim using source and chunk_id.
If unsupported, answer exactly: {REFUSAL}
Question: {question}
Evidence:
{evidence}"""
    schema = {"type":"OBJECT","properties":{
        "answer":{"type":"STRING"},
        "citations":{"type":"ARRAY","items":{"type":"OBJECT","properties":{
            "source":{"type":"STRING"},"chunk_id":{"type":"STRING"}},
            "required":["source","chunk_id"]}}},
        "required":["answer","citations"]}
    response = client.models.generate_content(
        model=model, contents=prompt,
        config={"response_mime_type":"application/json",
                "response_schema":schema,"temperature":0})
    usage_meta = getattr(response, "usage_metadata", None)
    usage = {
        "input_tokens": _usage_value(usage_meta, "prompt_token_count", "input_token_count"),
        "output_tokens": _usage_value(usage_meta, "candidates_token_count", "output_token_count"),
        "total_tokens": _usage_value(usage_meta, "total_token_count"),
        "provider": "Google Gemini", "model": model,
    }
    return json.loads(response.text), usage

#function to generate an answer using a fallback OpenAI-compatible API, constructing a prompt with the question and retrieved evidence, and specifying a JSON format for the expected response.
def _fallback_answer(question, retrieved):
    import urllib.request
    key=os.getenv("FALLBACK_API_KEY")
    if not key: raise RuntimeError("FALLBACK_API_KEY not configured.")
    base=os.getenv("FALLBACK_BASE_URL","https://api.groq.com/openai/v1").rstrip("/")
    model=os.getenv("FALLBACK_MODEL","llama-3.3-70b-versatile")
    evidence="\n\n".join(
        f"[source={c['source']} chunk_id={c['chunk_id']}]\n{c['text']}"
        for c in retrieved)
    prompt=f"""Answer only from evidence; unsupported question must be answered exactly \"{REFUSAL}\".
Return JSON with answer and citations array (source, chunk_id).
Question: {question}
Evidence: {evidence}"""
    payload={"model":model,"temperature":0,"response_format":{"type":"json_object"},
        "messages":[{"role":"user","content":prompt}]}
    req=urllib.request.Request(base+"/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Authorization":"Bearer "+key,"Content-Type":"application/json"})
    with urllib.request.urlopen(req,timeout=45) as response:
        body=json.loads(response.read())
    choice=json.loads(body["choices"][0]["message"]["content"])
    usage_meta=body.get("usage",{})
    usage={"input_tokens":int(usage_meta.get("prompt_tokens",0) or 0),
           "output_tokens":int(usage_meta.get("completion_tokens",0) or 0),
           "total_tokens":int(usage_meta.get("total_tokens",0) or 0),
           "provider":"OpenAI-compatible fallback", "model":model,
           "pricing_note":"Fallback cost is not calculated; provider rates vary."}
    return choice, usage

def _record_cost(usage):
    input_tokens=int(usage.get("input_tokens",0) or 0)
    output_tokens=int(usage.get("output_tokens",0) or 0)
    # Calculate only for Gemini at the configured standard global rates.
    if usage.get("provider") == "Google Gemini":
        cost=calculate_cost_usd(input_tokens, output_tokens)
        record={**usage, "estimated_cost_usd":cost,
                "input_rate_usd_per_million":0.30, "output_rate_usd_per_million":2.50,
                "pricing_basis":"Gemini 3.5 Flash-Lite standard global list rates"}
        log_usage(record, ROOT / "results" / "cost_log.jsonl")
        return {**usage, "estimated_cost_usd":cost}
    return usage

def answer_question(question: str, retrieved: list[dict]) -> dict:
    if not retrieved: return {"answer":REFUSAL,"citations":[]}
    tries=max(1,int(os.getenv("GEMINI_RETRIES","3")))
    errors=[]; result=None; usage=None
    for attempt in range(tries):
        try:
            result, usage=_gemini_answer(question,retrieved); break
        except Exception as exc:
            errors.append("Gemini: "+str(exc))
            msg=str(exc).lower()
            retryable=any(x in msg for x in ("503","unavailable","429","resource_exhausted","500","internal"))
            if not retryable or attempt==tries-1: break
            time.sleep(min(2**attempt,8))
    if result is None and os.getenv("FALLBACK_API_KEY"):
        try: result, usage=_fallback_answer(question,retrieved)
        except Exception as exc: errors.append("Fallback: "+str(exc))
    if result is None:
        return {"answer":REFUSAL,"citations":[],"error":"All configured LLM attempts failed. "+" | ".join(errors)}
    allowed={(c["source"],c["chunk_id"]) for c in retrieved}
    citations=[]
    for c in result.get("citations",[]):
        pair=(c.get("source"),c.get("chunk_id"))
        if pair in allowed and pair not in {(x["source"],x["chunk_id"]) for x in citations}:
            citations.append({"source":pair[0],"chunk_id":pair[1]})
    answer=str(result.get("answer"," ")).strip()
    if not answer or answer==REFUSAL or not citations:
        # The generation was still billable, so retain usage in the result/log.
        cost_usage=_record_cost(usage) if usage else None
        output={"answer":REFUSAL,"citations":[]}
        if cost_usage: output["usage"] = cost_usage
        return output
    cost_usage=_record_cost(usage) if usage else None
    output={"answer":answer,"citations":citations}
    if cost_usage: output["usage"] = cost_usage
    return output
