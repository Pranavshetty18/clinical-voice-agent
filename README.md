# Clinical Voice Agent

A clinical voice-agent prototype: speech in, a LangGraph agent workflow over
retrieved clinical notes, a structured cited patient summary stored in MongoDB,
red-flag escalation, and a spoken/text response out.

> **Synthetic data only.** All patients and notes are fictional. This is a
> portfolio prototype, not medical advice and not for clinical use.

## Why this exists

Healthcare AI teams (voice agents, clinical summarisation, agent orchestration)
need systems that are safe before they are clever: PII removed before anything
else touches the text, retrieval restricted to the right patient *before*
search, structured output enforced by schema, red flags escalated
deterministically, and every step observable for evals. This project is a small,
honest version of that shape.

## Architecture

```mermaid
flowchart LR
    A[Audio upload] -->|faster-whisper STT<br/>or transcript fallback| B[intake]
    B --> C[redact PII]
    C --> D[retrieve notes<br/>TF-IDF, patient-filtered]
    D --> E[summarise<br/>structured output]
    E --> F{safety check<br/>red flags?}
    F -->|yes| G[escalate:<br/>clinician review]
    F -->|no| H[store in MongoDB]
    G --> H
    H --> I[respond<br/>text or TTS]
```

Agent orchestration is a real **LangGraph** `StateGraph` (`app/agent.py`) with a
typed state schema, one node per step, and a conditional edge after
`safety_check`. The visited-node trace is returned in every API response, so
orchestration behaviour is observable and testable.

| Layer | Implementation | Notes |
|---|---|---|
| API | FastAPI | `/sessions/text`, `/sessions/audio`, `/sessions/{id}`, `/tts`, `/health` |
| Agent orchestration | LangGraph state graph | intake → redact → retrieve → summarise → safety_check → (escalate) → store → respond |
| Speech-to-text | faster-whisper (optional) | `STT_BACKEND=faster-whisper`, `WHISPER_MODEL=tiny`; transcript fallback otherwise |
| Text-to-speech | gTTS (optional) / text fallback | `TTS_BACKEND=gtts`; default returns clearly-labelled text |
| Retrieval (RAG) | TF-IDF over synthetic physio notes | patient filter applied **before** ranking; cited excerpts |
| Summarisation | deterministic local extractor; optional LLM | `LLM_BASE_URL` (OpenAI-compatible/Ollama) + `LLM_MODEL`; schema-validated, falls back safely |
| Prompt engineering | versioned prompts module | `app/prompts.py`: system prompt, few-shot examples, JSON schema, output validation |
| Structured output | Pydantic `PatientSummary` | conditions, exercises, red_flags, follow_up, citations |
| Storage | MongoDB via pymongo | docker-compose provides mongo; mongomock in-memory fallback for dev/tests |
| AI evals | golden set + eval script | `scripts/evaluate.py`, synthetic cases, see below |

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
uvicorn app.main:app --reload
```

No API keys, no servers, no audio hardware required: storage falls back to
in-memory mongomock, STT accepts a transcript, TTS returns text.

```bash
curl -X POST localhost:8000/sessions/text -H 'content-type: application/json' -d '{
  "patient_id": "patient-001",
  "transcript": "Lower back pain improving, no numbness. Glute bridge daily. Follow up in three weeks.",
  "speak_response": true}'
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
python -m pytest -q          # 24 tests
python -m scripts.evaluate   # AI evals on the synthetic golden set
```

Measured on the 10-case synthetic golden set (`data/golden_cases.json`,
fictional patients): conditions recall accuracy 1.00, exercises recall
accuracy 1.00, follow-up accuracy 1.00, red-flag precision/recall/F1 1.00.
Read that honestly: the set is tiny and the default summariser is a keyword
extractor, so perfect scores mostly prove the harness works and catches
regressions (especially negation: "no numbness", "denies tingling",
"weakness has resolved" must not escalate). It says nothing clinical.

## Design trade-offs

- **Red flags from the current transcript only.** Historical notes mentioning
  night pain must not escalate today's session; conditions/exercises merge
  history, safety signals do not.
- **Access filter before retrieval**, not after: another patient's notes are
  never ranked, scored or leaked into citations.
- **Deterministic summariser by default.** No key, no network, reproducible
  evals. The LLM path exists behind the same Pydantic schema with a safe
  fallback, so model failure degrades quality, never availability.
- **Negation handling is window-based**, not ML: simple, testable, and its
  limits are obvious (double negation and long-range scope will fool it).
- **Fallbacks are labelled, not hidden**: `/health` and every response report
  the actual storage/STT/TTS backend in use.

## Explain it in an interview

- [ ] Draw the LangGraph nodes and say why safety_check is a conditional edge,
      not an `if` inside summarise.
- [ ] Explain why redaction runs before retrieval, and patient filtering
      before ranking.
- [ ] Walk through negation handling and one case it would get wrong.
- [ ] Explain the prompt versioning, few-shot examples, and how structured
      output is validated (and what happens when the LLM returns garbage).
- [ ] Describe the eval harness: golden set, field accuracy, red-flag
      precision/recall, and why 1.00 on 10 synthetic cases is not a clinical claim.
- [ ] Say what changes for production: real ASR/TTS, auth, audit logging,
      clinician-in-the-loop review, proper vector DB, monitoring.

## Layout

```
app/        agent.py (LangGraph), main.py (FastAPI), prompts.py, retrieval.py,
            summary.py, speech.py, storage.py, redaction.py, schemas.py
data/       sample_notes.json (synthetic), golden_cases.json (evals)
scripts/    evaluate.py
tests/      agent, API, storage/speech tests
```
