"""!
@brief literature_crosscheck(): a drug is "known" when its name appears as a whole word in a
       trial intervention, so dose and form suffixes still match and substrings do not.
@see docs/modules/validation.md
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

import validation  # noqa: E402


def test_whole_word_match_ignores_doses_and_case(monkeypatch) -> None:
    monkeypatch.setattr(validation, "collect_validation_list",
                        lambda: ["Rivastigmine 9.5 mg/24 h (10 cm^2)", "Simvastatin", "Ginkgo biloba and Donepezil"])
    out = validation.literature_crosscheck(["rivastigmine", "SIMVASTATIN", "donepezil", "statin", "levetiracetam"])
    assert out["known"] == ["rivastigmine", "SIMVASTATIN", "donepezil"]
    assert out["novel"] == ["statin", "levetiracetam"]
