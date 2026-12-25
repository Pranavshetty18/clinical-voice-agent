"""TF-IDF retrieval over synthetic physiotherapy notes, with citations."""
from __future__ import annotations
import json
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from .schemas import Citation

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "sample_notes.json"

class NoteIndex:
    def __init__(self, path: Path = DATA_PATH):
        raw = json.loads(path.read_text())
        self.notes: list[dict] = []
        for patient in raw["patients"]:
            for note in patient["notes"]:
                self.notes.append({**note, "patient_id": patient["patient_id"]})
        self._vec = TfidfVectorizer(stop_words="english")
        self._matrix = self._vec.fit_transform([n["text"] for n in self.notes])

    def search(self, query: str, patient_id: str | None = None, k: int = 3) -> list[dict]:
        """Retrieve top-k notes. If patient_id is given, restrict to that patient
        BEFORE ranking (access policy before search, as in HP-RAG)."""
        idx = [i for i, n in enumerate(self.notes)
               if patient_id is None or n["patient_id"] == patient_id]
        if not idx:
            return []
        sims = cosine_similarity(self._vec.transform([query]), self._matrix[idx])[0]
        ranked = sorted(zip(idx, sims), key=lambda t: t[1], reverse=True)[:k]
        out = []
        for i, score in ranked:
            if score <= 0:
                continue
            n = self.notes[i]
            out.append({**n, "score": round(float(score), 4)})
        return out

def to_citations(notes: list[dict]) -> list[Citation]:
    return [Citation(note_id=n["note_id"], patient_id=n["patient_id"],
                     score=n["score"], excerpt=n["text"][:160]) for n in notes]
