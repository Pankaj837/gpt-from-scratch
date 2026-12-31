"""Run the weekly scripts end to end (offline; NLTK downloads and corpora are stubbed)."""

import runpy
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parent.parent


def run(script):
    return runpy.run_path(str(ROOT / script), run_name="__main__")


def test_week1(capsys):
    ns = run("Week1.py")
    assert list(ns["grouped"].index) == ["Eng", "Sci"]
    assert "Department averages" in capsys.readouterr().out


def test_week2_offline(monkeypatch, capsys):
    import nltk
    import nltk.corpus
    import nltk.tokenize

    downloads = []
    monkeypatch.setattr(nltk, "download", lambda name, quiet=False: downloads.append(name) or True)
    monkeypatch.setattr(nltk.tokenize, "word_tokenize", str.split)
    monkeypatch.setattr(nltk.corpus, "stopwords", SimpleNamespace(words=lambda lang: ["is", "it", "a"]))

    ns = run("Week2.py")
    assert {"punkt", "punkt_tab", "stopwords"} <= set(downloads)
    assert ns["clean_text"] == "natural language processing is amazing it helps computers understand text"
    assert "is" not in ns["filtered_tokens"] and "it" not in ns["filtered_tokens"]
    assert sorted(ns["y_test"]) == ["negative"] * 2 + ["positive"] * 2  # stratified split
    assert (ns["X_test_vec"].getnnz(axis=1) > 0).all()  # an all-zero row could only be guessed
    assert set(ns["predictions"]) == {"negative", "positive"}
    assert "Correct: 3 of 4" in capsys.readouterr().out


def test_week3_4():
    ns = run("Week3-4.py")
    assert [ns["perceptron"].predict(x) for x in ns["X"]] == [0, 0, 0, 1]
    assert ns["predictions"].round().int().flatten().tolist() == [0, 1, 1, 0]
