"""Knowledge cards for seed entities and lookup helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .normalize import InvalidStructureError
from .retrieval import ChemRetrievalEngine


def _fmt_number(value: Any) -> str:
    if value is None:
        return "NA"
    if isinstance(value, float):
        return f"{value:.3g}"
    return str(value)


def knowledge_text(record: dict[str, Any]) -> str:
    """Render one knowledge record into a compact text card."""

    props = record.get("properties", {})
    activity = record.get("bioactivity", {})
    outcomes = activity.get("outcome_counts", {}) or {}
    active = sum(
        value for key, value in outcomes.items() if str(key).lower().startswith("active")
    )
    inactive = sum(
        value for key, value in outcomes.items() if str(key).lower().startswith("inactive")
    )
    samples = activity.get("active_assay_samples", [])[:2]
    sample_text = "; ".join(
        f"{s.get('aid', '')} {s.get('assay_name', '')[:120]}" for s in samples
    )
    lit = record.get("literature", {})
    patents = record.get("patents", {})
    parts = [
        f"{record.get('name', record.get('entity_id', ''))}.",
        "Molecular formula " + str(props.get("molecular_formula", "NA")) + ".",
        "Molecular weight " + _fmt_number(props.get("molecular_weight")) + ".",
        "XLogP " + _fmt_number(props.get("XLogP")) + ".",
        "TPSA " + _fmt_number(props.get("TPSA")) + ".",
        "H-bond donors " + _fmt_number(props.get("HBondDonorCount")) + ".",
        "H-bond acceptors " + _fmt_number(props.get("HBondAcceptorCount")) + ".",
        "Rotatable bonds " + _fmt_number(props.get("RotatableBondCount")) + ".",
        f"BioAssay rows {activity.get('n_assay_rows', 'NA')}; "
        f"active {active}; inactive {inactive}; active assay samples {sample_text or 'none'}.",
        f"Literature references {lit.get('n_references', 'NA')}.",
        f"Patent identifiers listed {patents.get('n_patent_ids_listed', 'NA')}.",
    ]
    return " ".join(parts)


class KnowledgeStore:
    def __init__(self, payload: dict[str, Any]):
        self.payload = payload
        self.records: dict[str, dict[str, Any]] = payload.get("records", {})
        self._texts = {eid: knowledge_text(record) for eid, record in self.records.items()}

    @classmethod
    def load(cls, path: str | Path = "data/sample/knowledge.json") -> "KnowledgeStore":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def get(self, entity_id: str) -> dict[str, Any] | None:
        return self.records.get(entity_id)

    def text(self, entity_id: str) -> str:
        return self._texts[entity_id]

    def texts(self, entity_ids: list[str]) -> list[str]:
        return [self._texts[eid] for eid in entity_ids]

    def lookup_by_entity(self, entity_id: str) -> dict[str, Any]:
        record = self.records.get(entity_id)
        if record is None:
            return {"found": False, "error": {"code": "ENTITY_NOT_FOUND", "message": entity_id}}
        return {
            "found": True,
            "entity_id": entity_id,
            "name": record.get("name"),
            "properties": record.get("properties", {}),
            "bioactivity": record.get("bioactivity", {}),
            "literature": record.get("literature", {}),
            "patents": record.get("patents", {}),
            "search_text": self._texts[entity_id],
        }

    def lookup_by_smiles(
        self, smiles: str, engine: ChemRetrievalEngine
    ) -> dict[str, Any]:
        """Resolve a structure to its linked knowledge record via exact search."""

        try:
            response = engine.search_exact(smiles, top_k=5, include_vectors=False)
        except InvalidStructureError as exc:
            return {"found": False, "error": {"code": "INVALID_SMILES", "message": str(exc)}}
        except Exception as exc:
            return {"found": False, "error": {"code": "SEARCH_ERROR", "message": str(exc)}}
        if not response.ok:
            return {"found": False, "error": response.errors[0]}
        matches = [hit.entity_id for hit in response.results if hit.entity_id in self.records]
        if not matches:
            return {"found": False, "error": {"code": "NO_KNOWLEDGE_RECORD"}}
        return self.lookup_by_entity(matches[0])
