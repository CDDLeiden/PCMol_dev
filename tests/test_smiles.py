"""Vocabulary encode/decode and SMILES helpers."""

import numpy as np
import pytest

from pcmol.utils.smiles import VocSmiles, check_smiles, generate_alternative_smiles

TOKENS = [*list("CcNO=()123[]"), "[NH]", "[O-]", "L", "R", "EOS"]


@pytest.fixture
def voc(tmp_path):
    path = tmp_path / "voc_smiles.txt"
    path.write_text("\n".join(TOKENS))
    return VocSmiles(str(path), max_len=32)


def test_control_tokens_come_first(voc):
    assert voc.words[0] == "_" and voc.words[1] == "GO"
    assert voc.tk2ix["_"] == 0


def test_split_encode_decode_round_trip(voc):
    smiles = "CCO"
    tokens = voc.split(smiles)
    assert tokens[-1] == "EOS"
    encoded = voc.encode([tokens])
    decoded = voc.decode(encoded[0].numpy(), is_tk=False)
    assert decoded == smiles


def test_decode_expands_halogen_placeholders(voc):
    """'L' and 'R' stand in for Cl and Br in the vocabulary."""
    encoded = voc.encode([["L", "R", "C", "EOS"]])
    assert voc.decode(encoded[0].numpy(), is_tk=False) == "ClBrC"


def test_decode_stops_at_eos_and_skips_control(voc):
    ids = [voc.tk2ix["GO"], voc.tk2ix["C"], voc.tk2ix["EOS"], voc.tk2ix["O"]]
    assert voc.decode(np.array(ids), is_tk=False) == "C"


def test_bracket_atoms_stay_one_token(voc):
    assert "[NH]" in voc.split("C[NH]C")


def test_check_smiles_flags_validity():
    scores = check_smiles(["CCO", "not-a-molecule", "c1ccccc1"])
    assert scores[0, 0] == 1 and scores[1, 0] == 0 and scores[2, 0] == 1


def test_generate_alternative_smiles_returns_unique_variants():
    alts = generate_alternative_smiles("c1ccccc1C(=O)O", n_alternatives=5, n_attempts=200)
    assert len(alts) == len(set(alts))
    assert len(alts) <= 5
