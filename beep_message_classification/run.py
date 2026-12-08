"""
Pehla Kadam support triage: tag every message with one of 8 intents, draft replies
for a chosen set of messages, and report token usage + cost.

Usage (free tiers, no card needed):
    export GEMINI_API_KEY=...           # from aistudio.google.com/apikey
    python run.py                       # Gemini 3.1 Flash-Lite, free tier
    export GROQ_API_KEY=...             # from console.groq.com/keys
    python run.py --provider groq       # backup: gpt-oss-120b on Groq's free tier
    python run.py --mock                # offline dry run (no API calls, estimated tokens)

Outputs (in ./output):
    intents_all.csv     message_id, message, intent, source (rule | llm)
    final_sheet.csv     message_id, intent, draft_reply   <- import into Google Sheets
    draft_checks.csv    automatic policy checks on each draft (for human review)
    cost_report.json    tokens, API calls and cost per 1,000 messages
"""
import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

from normalize import normalize

ROOT = Path(__file__).parent
INTENTS = [
    "payment_failed", "refund_request", "certificate_not_received", "login_issue",
    "course_access", "price_question", "job_guarantee_question", "stop_messages",
]
# One message per intent + two harder cases (Hinglish payment, refund with unknown watch %).
DEFAULT_DRAFT_IDS = ["M018", "M080", "M012", "M114", "M005", "M006", "M061", "M024", "M046", "M044"]

# Deterministic opt-out rule: unsubscribing is a compliance action, so exact matches
# never depend on the model. Anything fuzzier (e.g. "mat bhejo message") goes to the LLM.
STOP_EXACT = {"stop", "unsubscribe", "unsubscribe me", "remove my number",
              "stop sending messages", "please stop sending messages"}

EMOJI_RE = re.compile("[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F000-\U0001F2FF]")


# --------------------------------------------------------------------------- LLM
class Usage:
    def __init__(self):
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0

    def add(self, i, o):
        self.calls += 1
        self.input_tokens += i
        self.output_tokens += o

    def as_dict(self):
        return {"api_calls": self.calls, "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens}


def estimate_tokens(text: str) -> int:
    # Rough rule of thumb (~4 chars/token for English; Hinglish is similar). Mock mode only.
    return max(1, len(text) // 4)


# Free-tier providers, both reached through their OpenAI-compatible endpoints.
PROVIDERS = {
    "gemini": {"base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
               "key_env": "GEMINI_API_KEY", "model": "gemini-3.1-flash-lite",
               "paid_price_in": 0.25, "paid_price_out": 1.50},
    "groq": {"base_url": "https://api.groq.com/openai/v1",
             "key_env": "GROQ_API_KEY", "model": "openai/gpt-oss-120b",
             "paid_price_in": None, "paid_price_out": None},  # check groq.com/pricing
}


class LLM:
    def __init__(self, provider, model, mock=False, mock_labels=None, temperature=None, sleep=0.0):
        self.model = model
        self.mock = mock
        self.mock_labels = mock_labels or {}
        self.temperature = temperature
        self.sleep = sleep  # pause between calls to stay under free-tier requests/minute
        if not mock:
            import os
            from openai import OpenAI  # pip install openai
            cfg = PROVIDERS[provider]
            key = os.environ.get(cfg["key_env"])
            if not key:
                sys.exit(f"Set {cfg['key_env']} (free key) or run with --mock")
            self.client = OpenAI(api_key=key, base_url=cfg["base_url"])

    def call(self, system, user, usage: Usage, max_tokens=4000):
        if self.mock:
            return self._mock_call(system, user, usage)
        kwargs = {"temperature": self.temperature} if self.temperature is not None else {}
        for attempt in range(5):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model, max_tokens=max_tokens,
                    messages=[{"role": "system", "content": system},
                              {"role": "user", "content": user}],
                    **kwargs,
                )
                if resp.usage:
                    usage.add(resp.usage.prompt_tokens, resp.usage.completion_tokens)
                else:
                    usage.add(0, 0)
                time.sleep(self.sleep)
                return resp.choices[0].message.content or ""
            except Exception as e:  # 429 rate limits / transient network errors
                if attempt == 4:
                    raise
                wait = 15 * (attempt + 1)  # free-tier per-minute limits reset within a minute
                print(f"  API error ({type(e).__name__}: {str(e)[:120]}); retrying in {wait}s", file=sys.stderr)
                time.sleep(wait)

    def _mock_call(self, system, user, usage):
        items = json.loads(user.split("\n", 1)[1])
        if "intent" in items[0]:  # draft call
            out = [{"message_id": it["message_id"], "reply": f"[MOCK DRAFT for {it['intent']}]"} for it in items]
        else:
            out = [{"message_id": it["message_id"],
                    "intent": self.mock_labels.get(normalize(it["message"]), "course_access")} for it in items]
        text = json.dumps(out)
        usage.add(estimate_tokens(system) + estimate_tokens(user), estimate_tokens(text))
        return text


def parse_json_array(text):
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    start, end = text.find("["), text.rfind("]")
    return json.loads(text[start:end + 1])


# ----------------------------------------------------------------- classification
def classify_batch(llm, system, batch, usage):
    payload = [{"message_id": r["message_id"], "message": r["message"]} for r in batch]
    user = "Classify these messages:\n" + json.dumps(payload, ensure_ascii=False)
    ids = {r["message_id"] for r in batch}
    for attempt in range(2):
        try:
            result = {o["message_id"]: o["intent"] for o in parse_json_array(llm.call(system, user, usage))}
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as e:
            print(f"  bad JSON from model ({e}); retry {attempt + 1}", file=sys.stderr)
            continue
        valid = {k: v for k, v in result.items() if k in ids and v in INTENTS}
        if len(valid) == len(ids):
            return valid
        print(f"  batch returned {len(valid)}/{len(ids)} valid labels; retry {attempt + 1}", file=sys.stderr)
    # Last resort: classify the missing ones individually.
    valid = valid if "valid" in locals() else {}
    for r in batch:
        if r["message_id"] not in valid:
            one = classify_batch(llm, system, [r], usage) if len(batch) > 1 else {}
            valid[r["message_id"]] = one.get(r["message_id"], "UNCLASSIFIED")
    return valid


def classify_all(llm, rows, system, batch_size, use_stop_rule, usage):
    labels, source = {}, {}
    to_llm = []
    for r in rows:
        if use_stop_rule and normalize(r["message"]) in STOP_EXACT:
            labels[r["message_id"]], source[r["message_id"]] = "stop_messages", "rule"
        else:
            to_llm.append(r)
    print(f"Rule handled {len(rows) - len(to_llm)} messages; sending {len(to_llm)} to the model "
          f"in batches of {batch_size}")
    for i in range(0, len(to_llm), batch_size):
        batch = to_llm[i:i + batch_size]
        res = classify_batch(llm, system, batch, usage)
        for mid, intent in res.items():
            labels[mid], source[mid] = intent, "llm"
        print(f"  batch {i // batch_size + 1}: {len(batch)} messages done")
    return labels, source


# ------------------------------------------------------------------------- drafts
def draft_replies(llm, rows_by_id, labels, draft_ids, policy, usage):
    system = (ROOT / "prompts" / "draft_system.txt").read_text().replace("{policy}", policy)
    payload = [{"message_id": m, "intent": labels[m], "message": rows_by_id[m]["message"]} for m in draft_ids]
    user = "Draft replies for:\n" + json.dumps(payload, ensure_ascii=False)
    out = parse_json_array(llm.call(system, user, usage))
    return {o["message_id"]: o["reply"].strip() for o in out}


def check_draft(intent, reply):
    issues = []
    words = len(reply.split())
    if words >= 60:
        issues.append(f"{words} words (limit is under 60)")
    if EMOJI_RE.search(reply):
        issues.append("contains emoji")
    low = reply.lower()
    if intent == "stop_messages" and ("\n" in reply.strip() or words > 15):
        issues.append("STOP reply should be one short line")
    if intent == "payment_failed":
        if "transaction" not in low and "utr" not in low:
            issues.append("does not ask for UPI transaction ID")
        if "5-7" not in low and "5 se 7" not in low and "5 to 7" not in low:
            issues.append("does not mention 5-7 working days")
    if intent == "job_guarantee_question" and re.search(r"\b(will get|pakka|guaranteed)\b", low):
        issues.append("possible job promise, review")
    return "; ".join(issues) or "ok"


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=ROOT / "data" / "support_messages_200.csv")
    ap.add_argument("--policy", default=ROOT / "data" / "reply_policy.txt")
    ap.add_argument("--provider", choices=list(PROVIDERS), default="gemini")
    ap.add_argument("--model", default=None, help="defaults to the provider's free model")
    ap.add_argument("--batch-size", type=int, default=25)
    ap.add_argument("--sleep", type=float, default=5.0, help="seconds between calls (free-tier RPM)")
    ap.add_argument("--temperature", type=float, default=None,
                    help="omit to use the provider default (Google recommends the default for Gemini 3)")
    ap.add_argument("--draft-ids", default=",".join(DEFAULT_DRAFT_IDS))
    ap.add_argument("--no-stop-rule", action="store_true", help="send STOP messages to the model too")
    ap.add_argument("--price-in", type=float, default=None,
                    help="paid-tier USD per 1M input tokens, for the 'at scale' cost (default: provider preset)")
    ap.add_argument("--price-out", type=float, default=None, help="paid-tier USD per 1M output tokens")
    ap.add_argument("--usd-inr", type=float, default=90.0, help="exchange rate for the INR figure")
    ap.add_argument("--mock", action="store_true", help="no API calls; uses reference labels + estimated tokens")
    ap.add_argument("--outdir", default=ROOT / "output")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(exist_ok=True)
    rows = list(csv.DictReader(open(args.input, encoding="utf-8")))
    rows_by_id = {r["message_id"]: r for r in rows}
    policy = Path(args.policy).read_text(encoding="utf-8")
    classify_system = (ROOT / "prompts" / "classify_system.txt").read_text(encoding="utf-8")

    mock_labels = {}
    if args.mock:
        ref = ROOT / "data" / "reference_template_labels.csv"
        mock_labels = {r["template"]: r["intent"] for r in csv.DictReader(open(ref, encoding="utf-8"))}
        print("MOCK MODE: no API calls. Labels come from the reference file; tokens are estimates.\n")
    preset = PROVIDERS[args.provider]
    args.model = args.model or preset["model"]
    args.price_in = args.price_in if args.price_in is not None else (preset["paid_price_in"] or 0.0)
    args.price_out = args.price_out if args.price_out is not None else (preset["paid_price_out"] or 0.0)
    llm = LLM(args.provider, args.model, mock=args.mock, mock_labels=mock_labels,
              temperature=args.temperature, sleep=0.0 if args.mock else args.sleep)
    print(f"Provider: {args.provider} | model: {args.model}")

    # 1. Classify
    cls_usage = Usage()
    labels, source = classify_all(llm, rows, classify_system, args.batch_size,
                                  not args.no_stop_rule, cls_usage)
    with open(outdir / "intents_all.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["message_id", "message", "intent", "source"])
        for r in rows:
            w.writerow([r["message_id"], r["message"], labels[r["message_id"]], source[r["message_id"]]])

    # 2. Draft replies
    draft_ids = [d.strip() for d in args.draft_ids.split(",") if d.strip()]
    draft_usage = Usage()
    drafts = draft_replies(llm, rows_by_id, labels, draft_ids, policy, draft_usage)
    with open(outdir / "draft_checks.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["message_id", "intent", "message", "draft_reply", "word_count", "auto_check"])
        for m in draft_ids:
            reply = drafts.get(m, "")
            w.writerow([m, labels[m], rows_by_id[m]["message"], reply, len(reply.split()),
                        check_draft(labels[m], reply)])

    # 3. Final sheet
    with open(outdir / "final_sheet.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["message_id", "intent", "draft_reply"])
        for r in rows:
            w.writerow([r["message_id"], labels[r["message_id"]], drafts.get(r["message_id"], "")])

    # 4. Cost
    def cost(u):
        return (u.input_tokens * args.price_in + u.output_tokens * args.price_out) / 1_000_000

    n = len(rows)
    report = {
        "provider": args.provider, "model": args.model, "mock_estimate": args.mock, "messages": n,
        "actual_cost_on_free_tier_usd": 0.0,
        "note": "cost_usd figures below = what the same tokens would cost on the PAID tier",
        "paid_prices_usd_per_mtok": {"input": args.price_in, "output": args.price_out},
        "classification": {**cls_usage.as_dict(), "cost_usd": round(cost(cls_usage), 6)},
        "drafting": {**draft_usage.as_dict(), "replies": len(draft_ids), "cost_usd": round(cost(draft_usage), 6)},
    }
    per_1k_cls = cost(cls_usage) / n * 1000
    per_reply = cost(draft_usage) / max(1, len(draft_ids))
    report["per_1000_messages"] = {
        "classification_only_usd": round(per_1k_cls, 4),
        "classification_plus_draft_for_every_message_usd": round(per_1k_cls + per_reply * 1000, 4),
        "classification_only_inr": round(per_1k_cls * args.usd_inr, 2),
    }
    (outdir / "cost_report.json").write_text(json.dumps(report, indent=2))

    counts = {i: sum(1 for v in labels.values() if v == i) for i in INTENTS}
    unclassified = sum(1 for v in labels.values() if v not in INTENTS)
    print("\nIntent counts:", json.dumps(counts, indent=2))
    if unclassified:
        print(f"WARNING: {unclassified} messages UNCLASSIFIED")
    print("\nCost report:", json.dumps(report, indent=2))
    print(f"\nWrote {outdir}/final_sheet.csv, intents_all.csv, draft_checks.csv, cost_report.json")


if __name__ == "__main__":
    main()
