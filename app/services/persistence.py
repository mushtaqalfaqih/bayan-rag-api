import json
import os
import tempfile
from typing import List

from app.services.document_store import DocumentStore, StoredDocument


class JsonStatePersistence:
    def __init__(self, path: str):
        self.path = path

    def save(self, store: DocumentStore) -> None:
        data = {"version": 1, "documents": store.export_state()}
        directory = os.path.dirname(os.path.abspath(self.path))
        fd, tmp_path = tempfile.mkstemp(dir=directory, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(data, handle, ensure_ascii=False)
            os.replace(tmp_path, self.path)
        except BaseException:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            raise

    def load(self, store: DocumentStore) -> List[StoredDocument]:
        if not os.path.exists(self.path):
            return []
        with open(self.path, encoding="utf-8") as handle:
            data = json.load(handle)
        if not isinstance(data, dict):
            raise ValueError("State file must contain a JSON object")
        return store.import_state(data.get("documents"), replace=True)
