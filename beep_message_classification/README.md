# Pehla Kadam support triage (Beep hiring task)

Tags each WhatsApp support message with one of 8 intents, drafts policy-compliant replies for 10 chosen messages, and reports cost per 1,000 messages.

## How it works

```
CSV ──► STOP rule (exact match) ──► stop_messages
   └──► everything else ──► Gemini 3.1 Flash-Lite (free tier), 25 messages per call, JSON out
                              └─► validate (8 labels only, every id present) ─► retry ─► per-message fallback
labels ──► 10 chosen messages ──► draft prompt (policy in prompt) ──► automatic policy checks ──► human review
```

- **Model:** `gemini-3.1-flash-lite` on Google's free Gemini API tier (no card needed). Backup: `openai/gpt-oss-120b` on Groq's free tier (`--provider groq`). Both use their OpenAI-compatible endpoints, so the code is the same. The policy is about 250 tokens, so it goes straight into the prompt. No retrieval (RAG) is needed.
- **Free-tier limits:** the script waits 5s between calls and retries on 429 errors. A full run is ~9 calls and takes about a minute.
- **STOP rule:** exact opt-out phrases ("stop", "unsubscribe", "remove my number") skip the model. Opt-outs are a compliance action and shouldn't depend on a model. Fuzzier phrasing ("mat bhejo message baar baar") goes to the model.
- **Validation:** any label outside the 8 intents, or a missing id, triggers a retry. Messages that still fail are classified one at a time. Anything still unresolved is marked `UNCLASSIFIED`, never guessed.

## Run it

```bash
pip install -r requirements.txt
export GEMINI_API_KEY=...          # free key: aistudio.google.com/apikey
python run.py                      # real run, about 9 API calls
# or: export GROQ_API_KEY=... && python run.py --provider groq   (free key: console.groq.com/keys)
python evaluate.py       # compare with hand labels + consistency check
python run.py --mock     # offline dry run, no API key needed
```

Options: `--provider gemini|groq`, `--model`, `--batch-size`, `--sleep`, `--temperature`, `--draft-ids M018,M080,...`, `--no-stop-rule`, `--price-in/--price-out` (USD per 1M tokens), `--usd-inr`.

Outputs in `output/`:
| File | What it is |
|---|---|
| `final_sheet.csv` | `message_id, intent, draft_reply`. Import this into Google Sheets |
| `intents_all.csv` | every message with its intent and whether the rule or the model labelled it |
| `draft_checks.csv` | each draft with word count and automatic policy checks |
| `cost_report.json` | API calls, real token counts, cost per 1,000 messages (free tier = $0; also shows paid-tier cost) |

## Files

- `prompts/classify_system.txt`: classification prompt (intent definitions, tie-break rules, 8 invented examples)
- `prompts/draft_system.txt`: reply prompt (`{policy}` is filled in from `data/reply_policy.txt`)
- `data/reference_template_labels.csv`: my hand labels for the 40 distinct templates, used only by `evaluate.py` and `--mock`
- `data/reference_drafts.csv`: my hand-written, policy-checked drafts to compare with the model's
- `normalize.py`: removes "Urgent!!", "Pls reply", "Bhai", "asap", "thanks", etc. Used for the consistency check only, not before classification

## Cost per 1,000 messages

**Actual cost of this workflow: $0.** It runs on Gemini's free tier.

That only holds at small volume, so I also worked out what it would cost on the paid tier at real support volume (hundreds of messages a day):

Formula: `cost = input_tokens × input_price + output_tokens × output_price`, then `÷ messages × 1,000`.

- Paid price for `gemini-3.1-flash-lite`: $0.25 per 1M input tokens, $1.50 per 1M output tokens (Google's Gemini API pricing page, Dec 2026).
- Token counts come from the `usage` field the API returns on every call, saved in `cost_report.json`.
- Each batch of 25 resends the system prompt (~700 tokens) plus about 15 tokens per message. Output is ~12 tokens per label.
- **Dry-run estimate (characters ÷ 4): about $0.03 per 1,000 messages for classification (~₹2.7 at ₹90/$).** Replace this with the real figure from `cost_report.json` after the live run.
- Drafting a reply for every message would add roughly $0.10–0.15 per 1,000 (replies are ~50 output tokens each).
- Ways to cut it further: Gemini's Batch API (cheaper, not instant), context caching for the system prompt, bigger batches.

**Free-tier caveats:** rate limits are low (requests per minute and per day), so this setup is fine for a demo but not for production traffic. On Gemini's free tier, Google may use the data to improve its products. That's fine for this fictional dataset, but real student messages would need the paid tier.

## Judgement calls (where the answer key may differ)

The 200 messages are 40 templates with noise added. Three templates fit two intents:

| Message | My label | Reason |
|---|---|---|
| "paisa kat gaya but course nahi khula", "UPI se pay kiya, amount deducted, access nahi mila" | payment_failed | Money debited with no access means the payment didn't complete. The policy reply (5-7 day reversal, ask for UPI ID) is the useful one here |
| "I paid 249 but it shows payment pending" | payment_failed | Payment status problem |
| "module 3 locked even after payment" | course_access | Payment worked; only part of the course is locked |
| "audio missing in lesson 4", "videos are not loading" | course_access | No content-issue intent exists; closest fit |
| "after certificate will companies call me" | job_guarantee_question | About job outcome, not the certificate |

## Limits

- 40 templates is a small test set. 100% agreement here doesn't prove the model handles new spellings, Devanagari, voice-note transcripts or messages with two requests.
- One intent per message: "refund do aur message mat bhejo" gets one label, so the second request is lost.
- No "other" intent: off-topic messages are forced into the closest of the 8.
- Drafts can't check facts the policy depends on (purchase date, % watched, whether 24h have passed), so they ask for them. A real system would look these up from the order database.
- Drafts for login_issue and course_access have no policy rules, so they only give safe generic steps. Every draft needs human review before sending.
- `evaluate.py` measures agreement with *my* labels, not the graders'.
