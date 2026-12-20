"""Headless smoke tests for CTGS constraint filters and sampling helpers."""

from __future__ import annotations

import subprocess
import sys

import pytest
import torch

import ctgs

studio = ctgs.load_studio_module()
ConstraintState = studio.ConstraintState
passes_all_constraints = studio.passes_all_constraints
apply_top_k_top_p = studio.apply_top_k_top_p


class TestConstraintState:
    def test_empty_has_no_active_constraints(self):
        cs = ConstraintState()
        assert not cs.has_active_constraints()

    def test_reset_clears_constraints(self):
        cs = ConstraintState(lipogram_banned_list=["e"], palindrome_enabled=True)
        assert cs.has_active_constraints()
        cs.reset()
        assert not cs.has_active_constraints()


class TestLexicalConstraints:
    def test_lipogram_banned(self):
        cs = ConstraintState(lipogram_banned_list=["e", "E"])
        assert passes_all_constraints(("cat", 0.5), cs)
        assert not passes_all_constraints(("tree", 0.5), cs)
        assert not passes_all_constraints(("Echo", 0.5), cs)

    def test_reverse_lipogram_required(self):
        cs = ConstraintState(reverse_lipogram_required_list=["a", "t"])
        assert passes_all_constraints(("cat", 0.5), cs)
        assert not passes_all_constraints(("car", 0.5), cs)

    def test_weak_reverse_lipogram(self):
        cs = ConstraintState(weak_reverse_lipogram_required_list=["x", "z"])
        assert passes_all_constraints(("jazz", 0.5), cs)
        assert not passes_all_constraints(("music", 0.5), cs)

    def test_starts_and_ends_with(self):
        cs = ConstraintState(starts_with_string="un", ends_with_string="ed")
        assert passes_all_constraints(("united", 0.5), cs)
        assert not passes_all_constraints(("uniting", 0.5), cs)
        assert not passes_all_constraints(("cited", 0.5), cs)

    def test_string_in_position(self):
        cs = ConstraintState(
            string_in_position_list=["a", "t"],
            string_in_position_index_list=[1, 2],
        )
        assert passes_all_constraints(("cat", 0.5), cs)
        assert not passes_all_constraints(("cot", 0.5), cs)
        assert not passes_all_constraints(("a", 0.5), cs)

    def test_length_constraints(self):
        assert passes_all_constraints(("four", 0.5), ConstraintState(constrained_length=4))
        assert not passes_all_constraints(("five!", 0.5), ConstraintState(constrained_length=4))
        assert passes_all_constraints(("hello", 0.5), ConstraintState(constrained_gt_length=4))
        assert not passes_all_constraints(("four", 0.5), ConstraintState(constrained_gt_length=4))
        assert passes_all_constraints(("cat", 0.5), ConstraintState(constrained_lt_length=4))
        assert not passes_all_constraints(("four", 0.5), ConstraintState(constrained_lt_length=4))


class TestStructuralAndPhoneticConstraints:
    def test_palindrome(self):
        cs = ConstraintState(palindrome_enabled=True)
        assert passes_all_constraints(("racecar", 0.5), cs)
        assert not passes_all_constraints(("racer", 0.5), cs)

    def test_anagram_and_partial_anagram(self):
        exact = ConstraintState(anagram_string="listen")
        assert passes_all_constraints(("silent", 0.5), exact)
        assert not passes_all_constraints(("tin", 0.5), exact)

        partial = ConstraintState(partial_anagram_string="listen")
        assert passes_all_constraints(("tin", 0.5), partial)
        assert not passes_all_constraints(("tinned", 0.5), partial)

    def test_isogram_and_reverse_isogram(self):
        iso = ConstraintState(isogram_count=1)
        assert passes_all_constraints(("dermatoglyphics", 0.5), iso)
        assert not passes_all_constraints(("letter", 0.5), iso)

        rev_iso = ConstraintState(reverse_isogram_count=2)
        assert passes_all_constraints(("deed", 0.5), rev_iso)
        assert not passes_all_constraints(("deer", 0.5), rev_iso)

    def test_edit_distance(self):
        cs = ConstraintState(string_edit_string="cat", string_edit_distance_threshold=1)
        assert passes_all_constraints(("bat", 0.5), cs)
        assert not passes_all_constraints(("dog", 0.5), cs)

    def test_phonetic_syllable_rhyme_meter(self):
        assert passes_all_constraints(("night", 0.5), ConstraintState(phonetic_matching_string="knight"))
        assert passes_all_constraints(("poetry", 0.5), ConstraintState(syllable_number=3))
        assert not passes_all_constraints(("cat", 0.5), ConstraintState(syllable_number=3))
        assert passes_all_constraints(("hat", 0.5), ConstraintState(rhyme_string="cat"))
        assert not passes_all_constraints(("orange", 0.5), ConstraintState(rhyme_string="cat"))
        assert passes_all_constraints(("above", 0.5), ConstraintState(meter_string="about"))


class TestSamplingHelpers:
    def test_apply_top_k(self):
        logits = torch.tensor([[1.0, 5.0, 3.0, 2.0, 4.0]])
        filtered = apply_top_k_top_p(logits, top_k=2, top_p=0.0)
        finite = torch.isfinite(filtered[0]).nonzero(as_tuple=True)[0].tolist()
        assert finite == [1, 4]

    def test_apply_top_p(self):
        logits = torch.tensor([[10.0, 1.0, -5.0, -10.0]])
        filtered = apply_top_k_top_p(logits, top_k=0, top_p=0.5)
        assert torch.isfinite(filtered[0, 0])
        assert not torch.isfinite(filtered[0, 3])

    def test_relaxation_levels_end_with_full_vocab(self):
        levels = list(studio._relaxation_levels(50, 0.5))
        assert levels[0] == (50, 0.5)
        assert levels[-1] == (0, 0.0)
        assert len(levels) >= 4

    def test_per_constraint_stats(self):
        old_banned = studio.constraints.lipogram_banned_list
        try:
            studio.constraints.lipogram_banned_list = ["e"]
            stats = studio._compute_per_constraint_stats([("cat", 0.4), ("tree", 0.3), ("dog", 0.3)])
            assert stats["All Strings Banned"] == 1
        finally:
            studio.constraints.lipogram_banned_list = old_banned

    def test_cli_help(self):
        proc = subprocess.run(
            [sys.executable, "-m", "ctgs", "--help"],
            capture_output=True,
            text=True,
            check=True,
        )
        assert "Constrained Text Generation Studio" in proc.stdout
