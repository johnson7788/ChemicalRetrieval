from chemretrieval.dataset import Dataset
from chemretrieval.knowledge import KnowledgeStore
from chemretrieval.retrieval import ChemRetrievalEngine


def test_knowledge_store_has_all_seed_records_and_texts():
    store = KnowledgeStore.load("data/sample/knowledge.json")
    assert len(store.records) == 28
    text = store.text("pubchem:CID2244")
    for token in ("Aspirin", "Molecular formula", "BioAssay", "Literature", "Patent"):
        assert token in text
    rec = store.get("pubchem:CID2244")
    assert rec["bioactivity"]["n_assay_rows"] > 0
    assert rec["literature"]["n_references"] >= 0
    assert rec["patents"]["n_patent_ids_listed"] >= 0


def test_knowledge_lookup_by_smiles_requires_exact_structure():
    ds = Dataset.load("data/sample")
    store = KnowledgeStore.load("data/sample/knowledge.json")
    engine = ChemRetrievalEngine(ds)
    found = store.lookup_by_smiles("CC(=O)Oc1ccccc1C(=O)O", engine)
    assert found["found"] is True
    assert found["entity_id"] == "pubchem:CID2244"
    assert found["name"] == "Aspirin"
    assert "XLogP" in found["properties"]
    missing = store.lookup_by_smiles("CCO", engine)
    assert missing["found"] is False
    bad = store.lookup_by_smiles("not-a-smiles", engine)
    assert bad["found"] is False


def test_knowledge_lookup_unknown_entity():
    store = KnowledgeStore.load("data/sample/knowledge.json")
    assert store.lookup_by_entity("none")["found"] is False
