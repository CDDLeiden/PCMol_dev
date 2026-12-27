"""Property calculation, including the QED shadowing regression."""

import pytest
from rdkit import Chem

from pcmol.utils.metrics import (
    PROPERTY_FUNCTIONS,
    SAScore,
    calculate_properties,
    calculate_property,
)

ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
CAFFEINE = "Cn1c(=O)c2c(ncn2C)n(C)c1=O"


@pytest.mark.parametrize("prop", sorted(PROPERTY_FUNCTIONS))
def test_every_property_returns_a_number(prop):
    """1.0 returned None for qed: the wrapper shadowed RDKit's and recursed,
    and the bare `except` turned the RecursionError into a None."""
    values = calculate_property([ASPIRIN, CAFFEINE], prop)
    assert len(values) == 2
    assert all(isinstance(v, (int, float)) and v is not None for v in values)


def test_qed_is_the_rdkit_implementation():
    from rdkit.Chem.QED import qed as rdkit_qed

    expected = rdkit_qed(Chem.MolFromSmiles(ASPIRIN))
    assert calculate_property([ASPIRIN], "qed")[0] == pytest.approx(expected)


def test_invalid_smiles_yield_none_not_an_exception():
    values = calculate_property(["not-a-molecule", "---", "", ASPIRIN], "logP")
    assert values[:3] == [None, None, None]
    assert values[3] is not None


def test_calculate_properties_matches_one_at_a_time():
    props = ["logP", "MW", "qed"]
    batched = calculate_properties([ASPIRIN, CAFFEINE], props)
    for prop in props:
        assert batched[prop] == calculate_property([ASPIRIN, CAFFEINE], prop)


def test_unknown_property_raises():
    with pytest.raises(KeyError, match="Unknown"):
        calculate_property([ASPIRIN], "not_a_property")


def test_sascore_is_in_range_and_ordered():
    """Aspirin is easier to make than a dense polycycle."""
    easy = SAScore(Chem.MolFromSmiles(ASPIRIN))
    hard = SAScore(Chem.MolFromSmiles("C1CC2CCC3C4CCC5CC(O)CCC5(C)C4CCC3(C)C2C1"))
    assert 1.0 <= easy <= 10.0 and 1.0 <= hard <= 10.0
    assert easy < hard
