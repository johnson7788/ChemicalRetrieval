"""RDKit-based structure normalization and deterministic identity helpers."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

_MAX_SMILES_LENGTH = 5000


class InvalidStructureError(ValueError):
    """Raised when a SMILES/SMARTS query cannot be parsed by RDKit."""


def standardize_smiles(
    smiles: str,
    *,
    keep_stereo: bool = True,
    strip_salts: bool = False,
    neutralize: bool = False,
) -> str:
    """Parse, sanitize and canonicalize a SMILES string.

    Default policy: keep explicit stereochemistry, remove explicit hydrogens,
    and do not merge salts or neutralize charges. All defaults are overridable
    for a documented dataset policy. Raises InvalidStructureError on bad input.
    """

    if not isinstance(smiles, str):
        raise InvalidStructureError("SMILES must be a string")
    text = smiles.strip()
    if not text:
        raise InvalidStructureError("SMILES must not be empty")
    if len(text) > _MAX_SMILES_LENGTH:
        raise InvalidStructureError(
            f"SMILES exceeds the {_MAX_SMILES_LENGTH}-character safety limit"
        )
    mol = Chem.MolFromSmiles(text)
    if mol is None:
        raise InvalidStructureError(f"RDKit could not parse SMILES: {text[:80]!r}")
    if strip_salts:
        chooser = rdMolStandardize.LargestFragmentChooser(True)
        mol = chooser.choose(mol)
        if mol is None:
            raise InvalidStructureError("salt stripping produced an empty molecule")
    if neutralize:
        mol = rdMolStandardize.Uncharger().uncharge(mol)
    mol = Chem.RemoveHs(mol)
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=keep_stereo)


def scaffold_smiles(smiles: str) -> str:
    """Return the canonical Bemis-Murcko scaffold ('' for acyclic molecules)."""

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise InvalidStructureError(f"RDKit could not parse SMILES: {smiles[:80]!r}")
    scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    if scaffold is None or scaffold.GetNumAtoms() == 0:
        return ""
    return Chem.MolToSmiles(scaffold, canonical=True, isomericSmiles=False)


def inchi_key(canonical_smiles: str) -> str:
    mol = Chem.MolFromSmiles(canonical_smiles)
    if mol is None:
        raise InvalidStructureError("cannot compute InChIKey for invalid structure")
    return Chem.MolToInchiKey(mol)


def connectivity_key(canonical_smiles: str) -> str:
    """Non-isomeric canonical SMILES, used to distinguish stereoisomers."""

    return standardize_smiles(canonical_smiles, keep_stereo=False)


def smiles_hash(canonical_smiles: str) -> str:
    """Stable hash of the canonical isomeric SMILES (exact identity key)."""

    return hashlib.sha256(canonical_smiles.encode("utf-8")).hexdigest()


def molecule_properties(canonical_smiles: str) -> dict[str, Any]:
    mol = Chem.MolFromSmiles(canonical_smiles)
    if mol is None:
        raise InvalidStructureError("cannot compute properties for invalid structure")
    return {
        "molecular_formula": rdMolDescriptors.CalcMolFormula(mol),
        "molecular_weight": round(float(Descriptors.MolWt(mol)), 4),
        "heavy_atoms": int(mol.GetNumHeavyAtoms()),
        "h_bond_donors": int(rdMolDescriptors.CalcNumHBD(mol)),
        "h_bond_acceptors": int(rdMolDescriptors.CalcNumHBA(mol)),
        "tpsa": round(float(rdMolDescriptors.CalcTPSA(mol)), 3),
        "rotatable_bonds": int(rdMolDescriptors.CalcNumRotatableBonds(mol)),
        "rings": int(rdMolDescriptors.CalcNumRings(mol)),
    }


def canonical_entity_payload(entity: dict[str, Any]) -> str:
    """Stable JSON payload for reproducibility metadata."""

    return json.dumps(entity, sort_keys=True, ensure_ascii=False)
