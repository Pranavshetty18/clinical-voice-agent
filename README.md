# Clinical Voice Agent

A clinical voice-agent prototype for **Indian code-switched speech**: patients
mix romanised Kannada/Hindi with English mid-sentence ("kaalu numbness ide",
"pair mein numbness nahi hai"), and the agent normalises that to canonical
English before retrieval, summarisation and a deterministic red-flag safety
check, stores a structured cited summary in MongoDB, and escalates red flags
for clinician review.

> **Synthetic data only.** All patients and notes are fictional. This is a
> portfolio prototype, not medical advice and not for clinical use.

## Why this exists

Healthcare AI teams (voice agents, clinical summarisation, agent orchestration)
need systems that are safe before they are clever: PII removed before anything
else touches the text, retrieval restricted to the right patient *before*
search, structured output enforced by schema, red flags escalated
deterministically, and every step observable for evals.

The India-specific problem most English-first prototypes miss: negation in
Kannada/Hindi is **postposed**. "Numbness illa" (Kannada) and "numbness nahi
hai" (Hindi) mean *no numbness* — the negator comes after the symptom. An
English keyword layer either misses the symptom vocabulary entirely
("ede novu" = chest pain, "jwara" = fever) or, if it recognises "numbness",
escalates a patient who just said they don't have it. This project makes that
layer explicit, transparent and tested.

## What's different

- **Code-switch normalisation node** (`app/codeswitch.py`): a transparent,
  auditable lexicon mapping romanised Kannada/Hindi symptom, body-part,
  negation and experiencer vocabulary to canonical English — `illa`/`nahi` →
  not, `ide`/`hai` → is present, `novu`/`dard` → pain, `kaalu`/`pair` → leg,
  `ede novu`/`seene mein dard` → chest pain. Every replacement is returned in
  the API response (`normalisation_replacements`) with `detected_languages`
  and `transcript_normalised`, so normalisation is inspectable, never a black
  box. Ambiguous words are contextual: "pair" only becomes "leg" when Hindi
  markers are present ("a pair of shoes" is untouched).
- **Clause-aware negation, not a character window** (`app/summary.py`):
  negators before *or shortly after* a flag within its clause suppress it;
  clauses split on punctuation and contrastives, so "numbness illa, aadare
  tingling ide" (no numbness, but tingling is present) escalates tingling
  only. Distant-historical mentions ("modalu … ittu, eega illa" — previously
  … was, now not) don't escalate; "chest pain last night" still does.
- **Experiencer detection**: "my father has chest pain", "nanna appage ede
  novu ide", "mere papa ko bukhar hai" do not escalate the patient — the flag
  is reported under `other_experiencer_red_flags` instead of silently
  dropped. Family + self in one clause still escalates (safe side).
  Negated/historical flags are likewise reported as `negated_red_flags`:
  every non-escalation is auditable.
- **ASR-noise robustness eval** (`app/asr_noise.py`): deterministic seeded
  corruptions (split words, typos, homophones, dropped negators/symptoms,
  dropped random words) re-run through the full agent, measuring red-flag
  recall degradation honestly — including the corruptions no downstream
  layer can fix. A small ASR-repair table rejoins split/mis-heard safety
  terms ("numb ness", "weekness", "chestpain") before extraction.
- **Per-node latency** in every response (`node_latencies_ms`) and in the
  eval report, plus a **failure taxonomy** in eval output classifying every
  error (negation false-escalation, experiencer false-escalation, missed
  code-switch flag, …) and per-tag precision/recall.

| Patient says | Normalised | Escalates? |
|---|---|---|
| "Kaalu numbness illa, tingling illa" | "Leg numbness not, tingling not" | No |
| "Kaalu numbness ide" | "Leg numbness is present" | Yes |
| "Pair mein numbness nahi hai" | "Leg in numbness not is present" | No |
| "Pair mein numbness hai aur kamzori bhi hai" | "Leg in numbness is present and weakness also is present" | Yes |
| "Numbness illa, aadare tingling ide" | "Numbness not, but tingling is present" | Yes (tingling) |
| "Nanna appage ede novu ide, aadare nanage kaalu numbness ide" | "My father chest pain is present, but I have leg numbness is present" | Yes (numbness; father's chest pain reported separately) |

## Architecture

```mermaid
flowchart LR
    A[Audio upload] -->|faster-whisper STT<br/>or transcript fallback| B[intake]
    B --> C[redact PII]
    C --> D[codeswitch_normalise<br/>kn/hi lexicon to English]
    D --> E[retrieve notes<br/>TF-IDF, patient-filtered]
    E --> F[summarise<br/>structured output]
    F --> G{safety check<br/>red flags?}
    G -->|yes| H[escalate:<br/>clinician review]
    G -->|no| I[store in MongoDB]
    H --> I
    I --> J[respond<br/>text or TTS]
```

Agent orchestration is a real **LangGraph** `StateGraph` (`app/agent.py`) with a
typed state schema, one node per step, and a conditional edge after
`safety_check`. Order is deliberate: redaction runs on the raw transcript
first; normalisation runs on the *redacted* text, so retrieval, summarisation
and safety see one language and never see PII. The visited-node trace and
per-node latencies are returned in every API response.

| Layer | Implementation | Notes |
|---|---|---|
| API | FastAPI | `/sessions/text`, `/sessions/audio`, `/sessions/{id}`, `/tts`, `/health` |
| Agent orchestration | LangGraph state graph | intake → redact → codeswitch_normalise → retrieve → summarise → safety_check → (escalate) → store → respond |
| Code-switch normalisation | transparent lexicon (`app/codeswitch.py`) | romanised Kannada/Hindi → canonical English; audit trail in response |
| Speech-to-text | faster-whisper (optional) | `STT_BACKEND=faster-whisper`, `WHISPER_MODEL=tiny`; transcript fallback otherwise |
| Text-to-speech | gTTS (optional) / text fallback | `TTS_BACKEND=gtts`; default returns clearly-labelled text |
| Retrieval (RAG) | TF-IDF over synthetic physio notes | patient filter applied **before** ranking; cited excerpts |
| Summarisation | deterministic local extractor; optional LLM | `LLM_BASE_URL` (OpenAI-compatible/Ollama) + `LLM_MODEL`; schema-validated, falls back safely; red flags always from the deterministic clause-aware classifier |
| Prompt engineering | versioned prompts module | `app/prompts.py` v1.1: postposed-negation + experiencer rules, code-switch few-shot, JSON schema, output validation |
| Structured output | Pydantic `PatientSummary` | conditions, exercises, red_flags, negated/other-experiencer flags, follow_up, citations |
| Storage | MongoDB via pymongo | docker-compose provides mongo; mongomock in-memory fallback for dev/tests |
| AI evals | golden set + eval script | `scripts/evaluate.py`: field accuracy, red-flag P/R/F1, failure taxonomy, per-tag metrics, node latency, ASR-noise robustness |

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
uvicorn app.main:app --reload
```

No API keys, no servers, no audio hardware required: storage falls back to
in-memory mongomock, STT accepts a transcript, TTS returns text.

### Easiest demo (no server)

`scripts/demo.py` runs three synthetic text sessions through the real agent
in-process (same code path as the API, minus HTTP) and prints each structured
summary and agent trace: Kannada code-switch with postposed negation
("numbness illa" — no escalation), Hindi code-switch red flags ("pair mein
numbness hai aur kamzori bhi hai" — escalation), and contrastive negation
("numbness illa, aadare tingling ide" — only tingling escalates).

```bash
python -m scripts.demo        # or equivalently: python scripts/demo.py
python -m scripts.demo --transcript "Kaalu numbness ide."   # your own text
```

Optional audio: transcription needs the faster-whisper backend. Without it
the demo explains that and falls back to the text demo instead of crashing
(or uses `--transcript-fallback`, mirroring the API).

```bash
pip install -r requirements-optional.txt
STT_BACKEND=faster-whisper WHISPER_MODEL=tiny python -m scripts.demo --audio visit.wav
python -m scripts.demo --audio visit.wav --transcript-fallback "Pair mein numbness nahi hai."
```

### API examples (curl)

Start the server first (`uvicorn app.main:app --reload`, above), then:

```bash
curl localhost:8000/health
# -> {"status":"ok","storage_backend":...,"stt_backend":"transcript",...}
```

```bash
curl -X POST localhost:8000/sessions/text -H 'content-type: application/json' -d '{
  "patient_id": "patient-001",
  "transcript": "Benne novu kammi ide, kaalu numbness illa. Glute bridge daily. Follow up in three weeks.",
  "speak_response": true}'
# -> escalation_required: false, detected_languages: ["kn", "en"],
#    transcript_normalised: "Back pain less is present, leg numbness not. ..."
```

Hindi red flags escalate; negated Hindi ("nahi hai") does not:

```bash
curl -X POST localhost:8000/sessions/text -H 'content-type: application/json' -d '{
  "patient_id": "patient-001",
  "transcript": "Pair mein numbness hai aur kamzori bhi hai. Kamar dard bhi hai."}'
# -> escalation_required: true, summary.red_flags: ["numbness", "weakness"],
#    agent_trace: [..., "safety_check", "escalate", "store", "respond"]

curl -X POST localhost:8000/sessions/text -H 'content-type: application/json' -d '{
  "patient_id": "patient-001",
  "transcript": "Pair mein numbness nahi hai, tingling bhi nahi hai."}'
# -> escalation_required: false, summary.negated_red_flags: ["numbness", "tingling"]
```

Audio upload without an STT backend, using the transcript fallback (the file
bytes are unused in this mode; with `STT_BACKEND=faster-whisper` they are
transcribed — see "Optional real speech" below). Without a fallback and
without a backend this returns `501` with the reason:

```bash
curl -X POST localhost:8000/sessions/audio \
  -F patient_id=patient-001 \
  -F transcript_fallback="Pair mein numbness nahi hai." \
  -F audio=@visit.wav
```

Fetch a stored session (use the `session_id` from a response above), list a
patient's sessions, and text-to-speech (text fallback unless
`TTS_BACKEND=gtts`):

```bash
curl localhost:8000/sessions/<session_id>
curl localhost:8000/patients/patient-001/sessions
curl -X POST localhost:8000/tts -H 'content-type: application/json' \
  -d '{"text": "Your follow up is in three weeks."}'
# -> {"backend": "text", "audio_base64": null, "text": "..."}
```

With MongoDB and the API together:

```bash
docker compose up --build   # api on :8000, mongo on :27017
```

Optional real speech:

```bash
pip install -r requirements-optional.txt
STT_BACKEND=faster-whisper WHISPER_MODEL=tiny uvicorn app.main:app
curl -X POST localhost:8000/sessions/audio \
  -F patient_id=patient-001 -F audio=@visit.wav
```

## Tests and evals

```bash
python -m scripts.demo       # in-process demo (see Quick start)
python -m pytest -q          # 53 tests
python -m scripts.evaluate   # AI evals on the synthetic golden set
```

Measured on the 24-case synthetic golden set (`data/golden_cases.json`:
10 English + 14 code-switch/adversarial — postposed negation, contrastive
negation, historical-resolved, family experiencer, ASR split-word):
conditions recall accuracy 1.00, exercises recall accuracy 1.00, follow-up
accuracy 1.00, red-flag precision/recall/F1 1.00 (TP 18, FP 0, FN 0),
failure taxonomy all-zero. Read that honestly: the set is small and the
default summariser is a keyword extractor, so perfect scores mostly prove
the harness works and catches regressions. It says nothing clinical.

### ASR-noise robustness (seed 42, corruptions of the normalised transcript)

Single-site = one seeded-chosen term/negator corrupted (ASR errors are
sparse); all-sites = every applicable site (worst case). Clean red-flag
recall is 1.00.

| Corruption | Variants | Recall (single) | Recall (all-sites) | Escalation acc. (single) | Failure mode |
|---|---|---|---|---|---|
| split_word ("numb ness", "chestpain") | 22 | 1.00 | 1.00 | 1.00 | repaired by ASR-repair table |
| homophone ("weekness", "chest pane") | 22 | 1.00 | 1.00 | 1.00 | repaired by ASR-repair table |
| typo (1 char deleted, "numbess") | 24 | 0.556 | 0.00 | 0.917 | **not repaired** — no fuzzy matching (see limitations) |
| drop_symptom | 24 | 0.556 | 0.00 | 0.917 | information destroyed; unrecoverable |
| drop_negator ("no numbness" → "numbness") | 14 | 1.00 | 1.00 | 0.50 | 7 false escalations (single-site), 8 (all-sites): unrecoverable |
| drop_random_word | 24 | 0.889 | 0.889 | 0.875 | 3 false escalations when the dropped word was a negator |

The honest reading: boundary/homophone errors are fully absorbed by the
deterministic repair table; a dropped negator is the dangerous failure —
it flips a denial into an escalation, and nothing downstream can know.
That is why production needs ASR confidence on negation words and a
confirmation prompt ("You said no numbness — correct?"), not a cleverer
keyword list. Typo'd safety terms are missed entirely; fuzzy matching
(edit distance) would recover some at the cost of false positives on
nearby words, which is a deliberate trade-off to evaluate, not assume.

Per-node latency on the golden set (mean ms, one run): intake 0.001,
redact 0.014, codeswitch_normalise 0.218, retrieve 0.584, summarise 0.194,
safety_check 0.001, escalate 0.002, store 0.098, respond 0.002 — ~1.1 ms
total excluding STT/TTS. Retrieval dominates; normalisation is cheap.

## Limitations

- **Lexicon, not a language model.** Coverage is the symptom/body/negation/
  experiencer vocabulary in `app/codeswitch.py` (107 kn/hi entries). Unseen words,
  spelling variants, other languages (Tamil, Telugu, Marathi…), and
  Kannada/Devanagari *script* pass through unnormalised. It does not
  translate arbitrary sentences; word order stays Kannada/Hindi, which the
  clause-aware extractor is designed around.
- **Real ASR is unverified.** faster-whisper is wired as an optional backend
  but has not been run here on real code-switched audio; romanisation of
  Kannada/Hindi by Whisper (script vs Latin, spelling choices) is exactly
  what would break the lexicon, and the synthetic corruption eval is a
  proxy, not a substitute. No audio dataset, no WER numbers.
- **Negation/experiencer scope is clause-level heuristics.** Double
  negation, long-range scope across clauses, quoted speech ("doctor said
  no numbness, but…"), and pronouns for family members ("she has chest
  pain") will fool it. Historical suppression only triggers on explicit
  distant markers ("previously", "last month"); "numbness last month and
  still present" is handled by the still-marker override, but subtler
  tense mixes are not.
- **No fuzzy matching** for typo'd safety terms (recall 0.556 single-site
  typo corruption above) — deliberate, pending a false-positive analysis.
- Tiny synthetic golden set (24 cases) written by the same person as the
  lexicon: perfect scores are a regression harness, not evidence of
  clinical or linguistic validity. Needs native-speaker review and real
  (consented, de-identified) transcripts before any stronger claim.

## Design trade-offs

- **Red flags from the current transcript only.** Historical notes mentioning
  night pain must not escalate today's session; conditions/exercises merge
  history, safety signals do not.
- **Deterministic safety classification even with the LLM summariser**: the
  LLM may write conditions/exercises, but red_flags always come from the
  clause-aware classifier, so safety behaviour is identical and testable
  whichever backend ran.
- **Access filter before retrieval**, not after: another patient's notes are
  never ranked, scored or leaked into citations.
- **Deterministic summariser by default.** No key, no network, reproducible
  evals. The LLM path exists behind the same Pydantic schema with a safe
  fallback, so model failure degrades quality, never availability.
- **Suppressed flags are reported, not hidden** (`negated_red_flags`,
  `other_experiencer_red_flags`), and **fallbacks are labelled**
  (`/health` and every response report the actual storage/STT/TTS backend).

## Explain it in an interview

- [ ] Why postposed negation breaks English-first keyword safety layers, with
      "numbness illa" vs "numbness ide" as the example.
- [ ] Draw the LangGraph nodes; why redact precedes normalise, why
      safety_check is a conditional edge, and why red-flag classification
      stays deterministic even when an LLM summarises.
- [ ] Walk through clause-aware negation and experiencer detection, and one
      case each would get wrong (double negation; pronoun experiencer).
- [ ] Explain the ASR-noise eval: single-site vs all-sites severity, why
      split/homophone errors are repaired but dropped negators cannot be,
      and what production does about that (ASR confidence + confirmation).
- [ ] Describe the eval harness: 24-case golden set, failure taxonomy,
      per-tag P/R, node latency, and why 1.00 on synthetic cases written
      alongside the lexicon is not a clinical claim.
- [ ] Say what changes for production: real code-switched ASR evaluation
      (WER by language mix), native-speaker lexicon review, fuzzy-match
      false-positive analysis, auth, audit logging, clinician-in-the-loop.

## Layout

```
app/        agent.py (LangGraph), codeswitch.py (kn/hi lexicon + ASR repairs),
            asr_noise.py (seeded corruptions), main.py (FastAPI), prompts.py,
            retrieval.py, summary.py, speech.py, storage.py, redaction.py,
            schemas.py
data/       sample_notes.json (synthetic), golden_cases.json (evals)
scripts/    demo.py (in-process demo), evaluate.py (field metrics, taxonomy,
            latency, ASR-noise)
tests/      agent, API, storage/speech, codeswitch, demo tests (53)
```
