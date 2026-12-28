"""Serializable schemas and validation for the multimodal chemical dataset."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import Any

KNOWN_MODALITIES = ("structure", "name", "image", "description", "property", "reaction")


@dataclass
class MoleculeEntity:
    """A canonical chemical entity identity.

    ``entity_id`` is namespaced by dataset, e.g. ``pubchem:CID2244``.
    """

    entity_id: str
    canonical_smiles: str
    inchi_key: str
    name: str | None = None
    iupac_name: str | None = None
    molecular_formula: str | None = None
    molecular_weight: float | None = None
    properties: dict[str, Any] = field(default_factory=dict)
    source: str | None = None
    source_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MoleculeEntity":
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown MoleculeEntity fields: {sorted(unknown)}")
        for key in ("entity_id", "canonical_smiles", "inchi_key"):
            if not isinstance(data.get(key), str) or not data[key]:
                raise ValueError(f"MoleculeEntity.{key} must be a non-empty string")
        weight = data.get("molecular_weight")
        if weight is not None:
            weight = float(weight)
        properties = data.get("properties") or {}
        if not isinstance(properties, dict):
            raise ValueError("MoleculeEntity.properties must be a mapping")
        return cls(
            entity_id=data["entity_id"],
            canonical_smiles=data["canonical_smiles"],
            inchi_key=data["inchi_key"],
            name=data.get("name"),
            iupac_name=data.get("iupac_name"),
            molecular_formula=data.get("molecular_formula"),
            molecular_weight=weight,
            properties=dict(properties),
            source=data.get("source"),
            source_id=data.get("source_id"),
        )


@dataclass
class ModalityRecord:
    """One non-primary view of an entity: name, image, text, etc."""

    entity_id: str
    modality: str
    value: str
    source: str | None = None
    source_id: str | None = None
    locator: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ModalityRecord":
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown ModalityRecord fields: {sorted(unknown)}")
        for key in ("entity_id", "modality", "value"):
            if not isinstance(data.get(key), str) or not data[key]:
                raise ValueError(f"ModalityRecord.{key} must be a non-empty string")
        return cls(**{k: data.get(k) for k in known})


@dataclass
class ReactionRecord:
    """A reaction is represented by canonical reactant/product SMILES."""

    reaction_id: str
    reactants: list[str] = field(default_factory=list)
    products: list[str] = field(default_factory=list)
    conditions: dict[str, Any] = field(default_factory=dict)
    source: str | None = None
    source_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ReactionRecord":
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown ReactionRecord fields: {sorted(unknown)}")
        if not isinstance(data.get("reaction_id"), str) or not data["reaction_id"]:
            raise ValueError("ReactionRecord.reaction_id must be a non-empty string")
        reactants = data.get("reactants") or []
        products = data.get("products") or []
        conditions = data.get("conditions") or {}
        if not isinstance(reactants, list) or not isinstance(products, list):
            raise ValueError("ReactionRecord.reactants/products must be lists")
        if not isinstance(conditions, dict):
            raise ValueError("ReactionRecord.conditions must be a mapping")
        return cls(
            reaction_id=data["reaction_id"],
            reactants=list(reactants),
            products=list(products),
            conditions=dict(conditions),
            source=data.get("source"),
            source_id=data.get("source_id"),
        )
