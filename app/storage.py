"""MongoDB storage for structured session summaries (pymongo).

Production: docker-compose provides MongoDB; set MONGODB_URI.
Dev/tests: if MONGODB_URI is unset or unreachable, fall back to mongomock
(in-memory MongoDB API) so the service and tests run with no server.
The active backend is reported honestly in every response.
"""
from __future__ import annotations
import os, uuid
from datetime import datetime, timezone

class SessionStore:
    def __init__(self, uri: str | None = None):
        uri = uri or os.getenv("MONGODB_URI")
        self.backend = "mongomock (in-memory fallback)"
        client = None
        if uri:
            try:
                from pymongo import MongoClient
                client = MongoClient(uri, serverSelectionTimeoutMS=1500)
                client.admin.command("ping")
                self.backend = "mongodb"
            except Exception:
                client = None
        if client is None:
            import mongomock
            client = mongomock.MongoClient()
        self.collection = client["clinical_voice_agent"]["sessions"]

    def save(self, document: dict) -> str:
        doc = {**document,
               "session_id": document.get("session_id") or uuid.uuid4().hex[:16],
               "created_at": datetime.now(timezone.utc).isoformat()}
        self.collection.insert_one(doc)
        return doc["session_id"]

    def get(self, session_id: str) -> dict | None:
        doc = self.collection.find_one({"session_id": session_id}, {"_id": 0})
        return doc

    def list_for_patient(self, patient_id: str) -> list[dict]:
        return list(self.collection.find({"patient_id": patient_id}, {"_id": 0}))
