import pytest

from chemretrieval.normalize import (
    InvalidStructureError,
    connectivity_key,
    inchi_key,
    molecule_properties,
    scaffold_smiles,
    smiles_hash,
    standardize_smiles,
)


def test_canonicalization_is_order_independent():
    a = standardize_smiles("C(C(=O)O)c1ccccc1")
    b = standardize_smiles("O=C(O)Cc1ccccc1")
    assert a == b
    assert smiles_hash(a) == smiles_hash(b)
    assert inchi_key(a).count("-") == 2


def test_stereochemistry_is_preserved_by_default():
    l_alanine = standardize_smiles("C[C@H](N)C(=O)O")
    d_alanine = standardize_smiles("C[C@@H](N)C(=O)O")
    assert l_alanine != d_alanine
    assert smiles_hash(l_alanine) != smiles_hash(d_alanine)
    assert connectivity_key(l_alanine) == connectivity_key(d_alanine)


def test_salt_and_neutralization_are_explicit_options():
    salt = "CC(=O)[O-].[Na+]"
    assert standardize_smiles(salt) == salt
    assert standardize_smiles(salt, strip_salts=True) == "CC(=O)[O-]"
    assert standardize_smiles(salt, strip_salts=True, neutralize=True) == "CC(=O)O"
    # Uncharger neutralizes ionizable organic groups, not metal counterions.
    assert standardize_smiles(salt, neutralize=True) == salt
    assert standardize_smiles("CC[NH3+]", neutralize=True) == "CCN"


@pytest.mark.parametrize("bad", ["", "   ", "not-a-smiles", "C1CC", None])
def test_invalid_structures_raise_explicitly(bad):
    with pytest.raises(InvalidStructureError):
        standardize_smiles(bad)


def test_overlong_smiles_rejected():
    with pytest.raises(InvalidStructureError, match="safety limit"):
        standardize_smiles("C" * 5001)


def test_scaffold_groups_benzene_derivatives_and_separates_acyclic():
    assert scaffold_smiles("Cc1ccccc1") == scaffold_smiles("Oc1ccccc1")
    assert scaffold_smiles("CCO") == ""
    assert scaffold_smiles("CCO") != scaffold_smiles("c1ccccc1")


def test_molecule_properties_are_rdkit_values():
    props = molecule_properties(standardize_smiles("CC(=O)Oc1ccccc1C(=O)O"))
    assert props["molecular_formula"] == "C9H8O4"
    assert props["heavy_atoms"] == 13
    assert props["rings"] == 1
    assert props["h_bond_donors"] == 1
