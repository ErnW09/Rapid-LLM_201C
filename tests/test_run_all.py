"""Project 1 (AFD): the one-command runner (run_all.py) picks, orders and reports steps correctly."""

import argparse

import pytest

import afd_compose as ac
import afd_sweep as sw
import run_all as ra


def test_every_study_is_a_step():
    names = [s.name for s in ra.STEPS]
    compose = {k for k in vars(ac) if k.startswith("study_") and k.count("_") == 1}
    assert {f"study_{n}" for n in names} >= compose, "a study in afd_compose.py has no step"
    assert {"required", "slide_numbers", "validation", "plots"} <= set(names)
    for n in ("slide_numbers", "validation"):
        assert callable(getattr(sw, f"study_{n}"))
    assert len(names) == len(set(names))


def test_select_keeps_canonical_order():
    names = [s.name for s in ra.select(ra.STEPS, ["gain_end", "required", "two_gpu"], None)]
    assert names == ["required", "two_gpu", "gain_end"]
    assert "eight_gpu" not in [s.name for s in ra.select(ra.STEPS, None, ["eight_gpu"])]
    with pytest.raises(SystemExit):
        ra.select(ra.STEPS, ["c99"], None)
    with pytest.raises(SystemExit):
        ra.select(ra.STEPS, None, ["c99"])
    with pytest.raises(SystemExit):
        ra.select(ra.STEPS, ["two_gpu"], ["two_gpu"])


def _steps(log):
    def ok(name):
        return ra.Step(name, name, lambda args: log.append(name))

    def boom(args):
        log.append("bad")
        raise RuntimeError("boom")

    def skip(args):
        raise ra.Skipped("no matplotlib")

    return [ok("a"), ra.Step("bad", "fails", boom), ra.Step("s", "skips", skip), ok("b")]


def test_run_stops_at_the_first_failure_by_default():
    log = []
    res = ra.run(_steps(log), argparse.Namespace(keep_going=False))
    assert log == ["a", "bad"]
    assert res["bad"][0] == "FAILED" and "b" not in res


def test_keep_going_runs_the_rest_and_skips_are_not_failures():
    log = []
    res = ra.run(_steps(log), argparse.Namespace(keep_going=True))
    assert log == ["a", "bad", "b"]
    assert res["s"][0] == "skipped" and res["b"][0] == "ok"


def test_list_runs_nothing(capsys):
    assert ra.main(["--list"]) == 0
    out = capsys.readouterr().out
    assert all(s.name in out for s in ra.STEPS)
