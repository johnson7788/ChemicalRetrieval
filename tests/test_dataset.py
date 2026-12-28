import json
from pathlib import Path

from chemretrieval.dataset import Dataset
from chemretrieval.schema import ModalityRecord, MoleculeEntity, ReactionRecord


def _dataset() -> Dataset:
    e1 = MoleculeEntity(
        entity_id="test:C1",
        canonical_smiles="CCO",
        inchi_key="LFQSCWFLJHTTHZ-UHFFFAOYSA-N",
        name="ethanol",
        properties={"XLogP": -0.3},
    )
    e2 = MoleculeEntity(
        entity_id="test:C2",
        canonical_smiles="CC(=O)O",
        inchi_key="QTBSBXVTEAMEQO-UHFFFAOYSA-N",
        name="acetic acid",
    )
    modalities = [
        ModalityRecord(entity_id="test:C1", modality="name", value="ethanol"),
        ModalityRecord(entity_id="test:C1", modality="image", value="images/c1.png"),
        ModalityRecord(entity_id="test:C1", modality="description", value="an alcohol"),
        ModalityRecord(entity_id="test:C2", modality="name", value="acetic acid"),
    ]
    reactions = [
        ReactionRecord(
            reaction_id="r1",
            reactants=["CCO"],
            products=["CC=O"],
            conditions={"temperature_c": 300},
            source="unit-test",
        )
    ]
    return Dataset(entities=[e1, e2], modalities=modalities, reactions=reactions,
                   metadata={"name": "unit-test"})


def test_save_load_roundtrip(tmp_path: Path):
    original = _dataset()
    original.save(tmp_path)
    loaded = Dataset.load(tmp_path)
    assert loaded.entities == original.entities
    assert loaded.modalities == original.modalities
    assert loaded.reactions == original.reactions
    assert loaded.metadata == original.metadata
    assert loaded.validate() == []


def test_coverage_counts_distinct_entities_and_pairs():
    coverage = _dataset().coverage()
    assert coverage["entity_count"] == 2
    assert coverage["modality_coverage"]["name"] == {
        "records": 2,
        "entities": 2,
        "fraction": 1.0,
    }
    assert coverage["modality_coverage"]["image"]["entities"] == 1
    assert coverage["modality_coverage"]["image"]["fraction"] == 0.5
    # C1 has name+image+description, C2 only name => no pair coverage.
    assert coverage["modality_pair_coverage"]["image+name"] == {
        "entities": 1,
        "fraction": 0.5,
    }
    assert coverage["modality_pair_coverage"]["name+structure"]["entities"] == 0


def test_validation_reports_missing_entity_and_duplicate():
    ds = _dataset()
    ds.modalities.append(
        ModalityRecord(entity_id="test:missing", modality="name", value="ghost")
    )
    ds.modalities.append(
        ModalityRecord(entity_id="test:C1", modality="name", value="ethanol")
    )
    errors = ds.validate()
    assert any("unknown entity" in error for error in errors)
    assert any("duplicate modality" in error for error in errors)


def test_validation_reports_duplicate_entities():
    ds = _dataset()
    ds.entities.append(ds.entities[0])
    assert any("duplicate entity_id" in error for error in ds.validate())


def test_load_rejects_unknown_schema_version(tmp_path: Path):
    _dataset().save(tmp_path)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(manifest.read_text().replace('"schema_version": 1', '"schema_version": 99'))
    import pytest

    with pytest.raises(ValueError, match="schema_version"):
        Dataset.load(tmp_path)


def test_real_seed_dataset_is_valid_and_fully_linked():
    ds = Dataset.load("data/sample")
    assert ds.validate() == []
    assert len(ds.entities) == 28
    cov = ds.coverage()
    for modality in ("structure", "name", "image", "description"):
        assert cov["modality_coverage"][modality]["fraction"] == 1.0
    assert cov["modality_coverage"]["reaction"]["records"] == 234
    assert cov["modality_coverage"]["reaction"]["entities"] == 6
    assert cov["modality_coverage"]["reaction"]["fraction"] == 0.2143
    assert cov["modality_coverage"]["property"]["entities"] == 0
    links = json.loads(open("data/sample/reaction_links.json", encoding="utf-8").read())
    assert links["n_linked_entities"] == 6
    assert links["n_reaction_records_linked"] == 234
