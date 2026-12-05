# tests/test_eval.py
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import psycopg
import pytest

import ragchat.eval.run_eval as run_eval_module
from ragchat.answer import REFUSAL
from ragchat.eval.run_eval import (
    INGEST_HINT,
    JUDGE_SYSTEM,
    _judge,
    contains_evidence,
    main,
    preflight,
    render_markdown,
    run_eval,
)
from ragchat.eval.validate_golden import EXPECTED_ITEMS, validate_golden
from ragchat.store import Hit

FIXTURES = Path(__file__).parent / "fixtures"


def _write_golden(tmp_path, items, name="g.jsonl"):
    golden = tmp_path / name
    golden.write_text(
        "".join(json.dumps(item) + "\n" for item in items), encoding="utf-8"
    )
    return golden


def _fixture_item(identifier="q1", page=2):
    return {"id": identifier, "question": "?", "file": "sample.pdf",
            "page": page, "evidence_phrase": "authentication"}


def _fixture_items(count):
    return [_fixture_item(f"q{i:02d}") for i in range(1, count + 1)]


def _item(identifier="q1", question="How long?", file="corpus/a.pdf", page=2,
          phrase="eight characters"):
    return {"id": identifier, "question": question, "file": file,
            "page": page, "evidence_phrase": phrase}


def _refusal_item(identifier="q41", question="What is the capital of Australia?",
                  category="unanswerable"):
    return {"id": identifier, "question": question,
            "expect_refusal": True, "category": category}


def _hit(file="corpus/a.pdf", page=2, text="eight characters", score=0.9):
    return Hit(file=file, page=page, chunk_index=0, text=text, score=score)


# --- validator -----------------------------------------------------------------

def test_validator_flags_a_wrong_page(tmp_path):
    golden = _write_golden(tmp_path, [_fixture_item(page=1)])
    problems = validate_golden(golden, FIXTURES, expected_items=1)
    assert problems and "page 1" in problems[0]


def test_validator_accepts_a_correct_entry(tmp_path):
    golden = _write_golden(tmp_path, [_fixture_item()])
    assert validate_golden(golden, FIXTURES, expected_items=1) == []


def test_validator_rejects_an_empty_file(tmp_path):
    golden = _write_golden(tmp_path, [])

    problems = validate_golden(golden, FIXTURES)

    assert len(problems) == 1
    assert f"expected {EXPECTED_ITEMS} items, found 0" in problems[0]


def test_validator_rejects_a_short_golden_set(tmp_path):
    golden = _write_golden(tmp_path, _fixture_items(EXPECTED_ITEMS - 1))

    problems = validate_golden(golden, FIXTURES)

    assert problems == [f"expected {EXPECTED_ITEMS} items, found {EXPECTED_ITEMS - 1}"]


def test_validator_flags_a_duplicate_id(tmp_path):
    golden = _write_golden(tmp_path, [_fixture_item("q1"), _fixture_item("q1")])

    problems = validate_golden(golden, FIXTURES, expected_items=2)

    assert problems == ["q1: duplicate id"]


def test_validator_reports_malformed_json_without_traceback(tmp_path):
    golden = tmp_path / "g.jsonl"
    golden.write_text(
        json.dumps(_fixture_item()) + "\n{not json\n", encoding="utf-8"
    )

    problems = validate_golden(golden, FIXTURES, expected_items=1)

    assert any("malformed JSON" in problem for problem in problems)


def test_validator_reports_a_missing_key_without_traceback(tmp_path):
    item = _fixture_item()
    del item["page"]
    golden = _write_golden(tmp_path, [item])
    empty_corpus = tmp_path / "corpus"
    empty_corpus.mkdir()

    problems = validate_golden(golden, empty_corpus, expected_items=1)

    assert problems == ["q1: missing required field(s): page"]


def test_validator_reports_a_wrong_type_without_traceback(tmp_path):
    item = _fixture_item()
    item["page"] = "two"
    golden = _write_golden(tmp_path, [item])
    empty_corpus = tmp_path / "corpus"
    empty_corpus.mkdir()

    problems = validate_golden(golden, empty_corpus, expected_items=1)

    assert problems == ["q1: wrong type: page must be an integer"]


def test_validator_flags_an_unrepresented_corpus_pdf(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    shutil.copy(FIXTURES / "sample.pdf", corpus / "a.pdf")
    shutil.copy(FIXTURES / "sample.pdf", corpus / "b.pdf")
    item = {"id": "q1", "question": "?", "file": "corpus/a.pdf",
            "page": 2, "evidence_phrase": "authentication"}
    golden = _write_golden(tmp_path, [item])

    problems = validate_golden(golden, corpus, expected_items=1)

    assert problems == ["corpus file not represented in golden set: b.pdf"]


def test_validator_accepts_a_well_formed_refusal_item(tmp_path):
    golden = _write_golden(tmp_path, [_fixture_item("q1"), _refusal_item("q41")])

    problems = validate_golden(
        golden, FIXTURES, expected_items=2, expected_answerable=1, expected_unanswerable=1
    )

    assert problems == []


@pytest.mark.parametrize("forbidden_field,value", [
    ("file", "sample.pdf"),
    ("page", 2),
    ("evidence_phrase", "authentication"),
])
def test_validator_rejects_refusal_item_with_source_fields(tmp_path, forbidden_field, value):
    item = _refusal_item("q41")
    item[forbidden_field] = value
    golden = _write_golden(tmp_path, [item])
    empty_corpus = tmp_path / "corpus"
    empty_corpus.mkdir()

    problems = validate_golden(golden, empty_corpus, expected_items=1)

    assert problems == [f"q41: refusal item must not include {forbidden_field}"]


def test_validator_rejects_refusal_item_with_wrong_category(tmp_path):
    golden = _write_golden(tmp_path, [_refusal_item("q41", category="off-topic")])
    empty_corpus = tmp_path / "corpus"
    empty_corpus.mkdir()

    problems = validate_golden(golden, empty_corpus, expected_items=1)

    assert problems == ["q41: refusal item category must be 'unanswerable'"]


# --- fakes ---------------------------------------------------------------------

class _FakeEmbedder:
    def embed(self, texts):
        return [[0.0] * 384 for _ in texts]


class _FakeStore:
    """One flat hit list reused for every search, or a list of per-search lists.

    The default k is deliberately small so a runner that forgets to pass k fails.
    """

    def __init__(self, hits):
        if hits and isinstance(hits[0], Hit):
            self._batches = [list(hits)]
        else:
            self._batches = [list(batch) for batch in hits]
        self._next = 0
        self.k_values = []
        self.queries = []
        self.hybrid_values = []

    def search(self, vector, k=1, query=None, hybrid=False):
        self.k_values.append(k)
        self.queries.append(query)
        self.hybrid_values.append(hybrid)
        if self._next < len(self._batches):
            batch = self._batches[self._next]
            self._next += 1
        else:
            batch = self._batches[-1] if self._batches else []
        return batch[:k]


class _FakeClient:
    """Answers with queued text and grades with queued judge replies."""

    def __init__(self, answers=("The minimum is eight characters [1].",),
                 judges=("SCORE 3 every claim is supported",)):
        self.answers = list(answers)
        self.judges = list(judges)
        self.messages = self

    def create(self, **kwargs):
        if kwargs.get("system") == JUDGE_SYSTEM:
            text = self.judges.pop(0)
        else:
            text = self.answers.pop(0)
        block = type("Block", (), {"type": "text", "text": text})()
        return type("Msg", (), {"content": [block]})()


# --- judge parser --------------------------------------------------------------

@pytest.mark.parametrize(("reply", "expected"), [
    ("SCORE 2. Mostly supported.", 2 / 3),
    ("**SCORE 3** Every claim is supported.", 1.0),
    ("3 sources were used; SCORE 2 mostly supported.", 2 / 3),
    ("`SCORE 1` partially supported.", 1 / 3),
])
def test_judge_reads_the_score_label(reply, expected):
    client = _FakeClient(judges=[reply])

    assert _judge(client, "m", "q", "a", "s") == pytest.approx(expected)


def test_judge_keeps_a_genuine_zero():
    client = _FakeClient(judges=["SCORE 0 contradicts the sources."])

    assert _judge(client, "m", "q", "a", "s") == 0.0


def test_judge_returns_none_when_no_score_is_present():
    client = _FakeClient(judges=["I cannot grade this answer."])

    assert _judge(client, "m", "q", "a", "s") is None


# --- evidence matching ---------------------------------------------------------

@pytest.mark.parametrize(("text", "phrase"), [
    ("Minimum of 15 characters", "minimum of 15 characters"),
    ("minimum of\n15 characters", "minimum of 15 characters"),
    ("minimum of  15\n\tcharacters", "minimum of 15 characters"),
    ("authen-\ntication is required", "authentication"),
    ("authen-\n tication is required", "authentication"),
])
def test_contains_evidence_normalises_case_and_whitespace(text, phrase):
    assert contains_evidence(text, phrase)


def test_contains_evidence_rejects_an_absent_phrase():
    assert not contains_evidence("something unrelated", "eight characters")


# --- metrics -------------------------------------------------------------------

def test_run_eval_averages_over_every_question(tmp_path):
    golden = _write_golden(tmp_path, [_item("q1"), _item("q2")])
    store = _FakeStore([
        [_hit("corpus/a.pdf", 2)],
        [_hit("corpus/a.pdf", 9, text="unrelated", score=0.4)],
    ])
    client = _FakeClient(answers=["Answer [1].", "Answer [1]."],
                         judges=["SCORE 3 supported", "SCORE 3 supported"])

    results = run_eval(golden, store, _FakeEmbedder(), client, "m", k=5)

    assert results["n"] == 2
    assert results["hit_at_k"] == 0.5
    assert results["mrr"] == 0.5
    assert results["grounding_rate"] == 0.5
    assert results["faithfulness"] == 1.0
    assert results["judge_unparsed"] == 0
    per_question = results["per_question"]
    assert [q["id"] for q in per_question] == ["q1", "q2"]
    assert [q["hit"] for q in per_question] == [True, False]
    assert [q["rank"] for q in per_question] == [1, None]
    assert [q["cited_gold_page"] for q in per_question] == [True, False]


def test_run_eval_scores_a_hit_at_rank_one(tmp_path):
    golden = _write_golden(tmp_path, [_item(page=2)])

    results = run_eval(golden, _FakeStore([_hit("corpus/a.pdf", 2)]),
                       _FakeEmbedder(), _FakeClient(), "m", k=5)

    assert results["n"] == 1
    assert results["hit_at_k"] == 1.0
    assert results["mrr"] == 1.0
    assert results["grounding_rate"] == 1.0
    assert results["faithfulness"] == 1.0


def test_run_eval_scores_a_miss_at_zero(tmp_path):
    """The retrieved page is not the gold page, so every retrieval metric must be 0."""
    golden = _write_golden(tmp_path, [_item(page=2)])
    hits = [_hit("corpus/a.pdf", 9, text="unrelated", score=0.4)]

    results = run_eval(golden, _FakeStore(hits), _FakeEmbedder(), _FakeClient(), "m", k=5)

    assert results["hit_at_k"] == 0.0
    assert results["mrr"] == 0.0
    assert results["grounding_rate"] == 0.0


def test_run_eval_evidence_on_a_non_gold_page_counts_only_for_evidence(tmp_path):
    golden = _write_golden(tmp_path, [_item(page=2, phrase="authentication")])
    hits = [_hit("corpus/a.pdf", 9, text="Authen-\ntication is required.", score=0.4)]
    client = _FakeClient(answers=["Answer [1]."])

    results = run_eval(golden, _FakeStore(hits), _FakeEmbedder(), client, "m", k=5)

    assert results["hit_at_k"] == 0.0
    assert results["mrr"] == 0.0
    assert results["grounding_rate"] == 0.0
    assert results["evidence_hit_at_k"] == 1.0
    assert results["evidence_mrr"] == 1.0
    assert results["evidence_grounding_rate"] == 1.0
    assert results["per_question"][0]["evidence_rank"] == 1
    assert results["per_question"][0]["cited_evidence"] is True


def test_run_eval_evidence_grounding_requires_a_cited_evidence_passage(tmp_path):
    golden = _write_golden(tmp_path, [_item(page=2)])
    hits = [
        _hit("corpus/a.pdf", 9, text="unrelated", score=0.9),
        _hit("corpus/a.pdf", 9, text="eight characters", score=0.8),
    ]
    client = _FakeClient(answers=["Answer [1]."])

    results = run_eval(golden, _FakeStore(hits), _FakeEmbedder(), client, "m", k=5)

    assert results["evidence_hit_at_k"] == 1.0
    assert results["evidence_mrr"] == 0.5
    assert results["evidence_grounding_rate"] == 0.0
    assert results["per_question"][0]["cited_evidence"] is False


def test_run_eval_evidence_grounding_accepts_a_cited_non_gold_evidence_passage(tmp_path):
    golden = _write_golden(tmp_path, [_item(page=2)])
    hits = [
        _hit("corpus/a.pdf", 9, text="unrelated", score=0.9),
        _hit("corpus/a.pdf", 9, text="eight characters", score=0.8),
    ]
    client = _FakeClient(answers=["Answer [2]."])

    results = run_eval(golden, _FakeStore(hits), _FakeEmbedder(), client, "m", k=5)

    assert results["evidence_grounding_rate"] == 1.0
    assert results["per_question"][0]["cited_evidence"] is True


def test_run_eval_mrr_uses_the_rank(tmp_path):
    golden = _write_golden(tmp_path, [_item(page=2)])
    hits = [
        _hit("corpus/a.pdf", 9, text="unrelated"),
        _hit("corpus/a.pdf", 2, text="eight characters", score=0.8),
    ]
    store = _FakeStore(hits)

    results = run_eval(golden, store, _FakeEmbedder(), _FakeClient(), "m", k=5)

    assert results["hit_at_k"] == 1.0
    assert results["mrr"] == 0.5
    assert store.k_values == [5]


def test_run_eval_passes_the_query_and_hybrid_flag_to_search(tmp_path):
    golden = _write_golden(tmp_path, [_item("q1", question="How long?")])
    store = _FakeStore([_hit("corpus/a.pdf", 2)])

    run_eval(golden, store, _FakeEmbedder(), _FakeClient(), "m", k=5, hybrid=True)

    assert store.queries == ["How long?"]
    assert store.hybrid_values == [True]


def test_run_eval_defaults_to_vector_search(tmp_path):
    golden = _write_golden(tmp_path, [_item("q1", question="How long?")])
    store = _FakeStore([_hit("corpus/a.pdf", 2)])

    run_eval(golden, store, _FakeEmbedder(), _FakeClient(), "m", k=5)

    assert store.queries == ["How long?"]
    assert store.hybrid_values == [False]


def test_run_eval_only_sees_the_top_k(tmp_path):
    golden = _write_golden(tmp_path, [_item(page=2)])
    hits = [_hit("corpus/a.pdf", page) for page in (9, 10, 11, 12, 13, 2)]
    store = _FakeStore(hits)

    results = run_eval(golden, store, _FakeEmbedder(), _FakeClient(), "m", k=5)

    assert results["hit_at_k"] == 0.0
    assert results["mrr"] == 0.0
    assert store.k_values == [5]


def test_run_eval_does_not_count_a_hit_on_a_suffix_named_file(tmp_path):
    """old-nist-sp-800-63b.pdf must not satisfy a gold item for nist-sp-800-63b.pdf."""
    golden = _write_golden(tmp_path, [_item(file="corpus/nist-sp-800-63b.pdf", page=2)])
    hits = [_hit("corpus/old-nist-sp-800-63b.pdf", 2)]

    results = run_eval(golden, _FakeStore(hits), _FakeEmbedder(), _FakeClient(), "m", k=5)

    assert results["hit_at_k"] == 0.0
    assert results["mrr"] == 0.0
    assert results["grounding_rate"] == 0.0


def test_run_eval_ranks_the_correct_file_not_just_the_page(tmp_path):
    """Both files have page 2; the wrong-file hit at rank 1 must not count as gold."""
    golden = _write_golden(tmp_path, [_item(file="corpus/nist-sp-800-63b.pdf", page=2)])
    hits = [
        _hit("corpus/old-nist-sp-800-63b.pdf", 2),
        _hit("corpus/nist-sp-800-63b.pdf", 2),
    ]

    results = run_eval(golden, _FakeStore(hits), _FakeEmbedder(), _FakeClient(), "m", k=5)

    assert results["hit_at_k"] == 1.0
    assert results["mrr"] == 0.5


def test_run_eval_grounding_requires_the_cited_gold_page(tmp_path):
    golden = _write_golden(tmp_path, [_item(page=2)])
    hits = [
        _hit("corpus/a.pdf", 2),
        _hit("corpus/a.pdf", 9, text="wrong page", score=0.8),
    ]
    client = _FakeClient(answers=["Supported by source [2]."])

    results = run_eval(golden, _FakeStore(hits), _FakeEmbedder(), client, "m", k=5)

    assert results["hit_at_k"] == 1.0
    assert results["mrr"] == 1.0
    assert results["grounding_rate"] == 0.0


def test_run_eval_faithfulness_uses_the_judge_score(tmp_path):
    golden = _write_golden(tmp_path, [_item(page=2)])
    client = _FakeClient(judges=["SCORE 1 partially supported"])

    results = run_eval(golden, _FakeStore([_hit("corpus/a.pdf", 2)]),
                       _FakeEmbedder(), client, "m", k=5)

    assert results["faithfulness"] == 0.333
    assert results["judge_unparsed"] == 0


def test_run_eval_excludes_unparsed_judge_scores(tmp_path):
    golden = _write_golden(tmp_path, [_item("q1"), _item("q2")])
    store = _FakeStore([[_hit("corpus/a.pdf", 2)], [_hit("corpus/a.pdf", 2)]])
    client = _FakeClient(
        answers=["Answer [1].", "Answer [1]."],
        judges=["SCORE 3 supported", "I cannot grade this answer."],
    )

    results = run_eval(golden, store, _FakeEmbedder(), client, "m", k=5)

    assert results["faithfulness"] == 1.0
    assert results["judge_unparsed"] == 1
    assert results["per_question"][1]["faithfulness"] is None


def test_run_eval_refusal_accuracy_and_denominator_isolation(tmp_path):
    golden = _write_golden(
        tmp_path,
        [_item("q1"), _item("q2"), _refusal_item("q41"), _refusal_item("q42")],
    )
    store = _FakeStore([
        [_hit("corpus/a.pdf", 2)],
        [_hit("corpus/a.pdf", 9, text="unrelated", score=0.4)],
        [_hit("corpus/a.pdf", 3, text="unrelated", score=0.3)],
        [_hit("corpus/a.pdf", 4, text="unrelated", score=0.2)],
    ])
    client = _FakeClient(
        answers=[
            "Minimum is eight characters [1].",
            "Answer [1].",
            REFUSAL,
            "I think it might be 5432.",
        ],
        judges=["SCORE 3 supported", "SCORE 3 supported"],
    )

    results = run_eval(golden, store, _FakeEmbedder(), client, "m", k=5)

    assert results["n"] == 4
    assert results["n_answerable"] == 2
    assert results["n_unanswerable"] == 2
    assert results["hit_at_k"] == 0.5
    assert results["mrr"] == 0.5
    assert results["grounding_rate"] == 0.5
    assert results["evidence_hit_at_k"] == 0.5
    assert results["evidence_mrr"] == 0.5
    assert results["evidence_grounding_rate"] == 0.5
    assert results["faithfulness"] == 1.0
    assert results["judge_unparsed"] == 0
    assert results["refusal_accuracy"] == 0.5
    assert results["false_refusal_rate"] == 0.0
    assert client.judges == []
    assert results["per_question"][2]["expect_refusal"] is True
    assert results["per_question"][2]["refused"] is True
    assert results["per_question"][2]["hit"] is None
    assert results["per_question"][2]["faithfulness"] is None
    assert results["per_question"][3]["refused"] is False


def test_run_eval_counts_refused_unanswerable_with_empty_hits(tmp_path):
    golden = _write_golden(tmp_path, [_item("q1"), _refusal_item("q41")])
    store = _FakeStore([
        [_hit("corpus/a.pdf", 2)],
        [],
    ])
    client = _FakeClient(
        answers=["Answer [1]."],
        judges=["SCORE 3 supported"],
    )

    results = run_eval(golden, store, _FakeEmbedder(), client, "m", k=5)

    assert results["n_answerable"] == 1
    assert results["n_unanswerable"] == 1
    assert results["refusal_accuracy"] == 1.0
    assert results["false_refusal_rate"] == 0.0
    assert results["hit_at_k"] == 1.0
    assert results["faithfulness"] == 1.0


def test_run_eval_false_refusal_rate_tracks_refused_answerable_questions(tmp_path):
    golden = _write_golden(tmp_path, [_item("q1"), _item("q2"), _refusal_item("q41")])
    store = _FakeStore([
        [_hit("corpus/a.pdf", 2)],
        [_hit("corpus/a.pdf", 2)],
        [_hit("corpus/a.pdf", 2)],
    ])
    client = _FakeClient(
        answers=[REFUSAL, "Answer [1].", REFUSAL],
        judges=["SCORE 0 refused", "SCORE 3 supported"],
    )

    results = run_eval(golden, store, _FakeEmbedder(), client, "m", k=5)

    assert results["n_answerable"] == 2
    assert results["n_unanswerable"] == 1
    assert results["false_refusal_rate"] == 0.5
    assert results["refusal_accuracy"] == 1.0
    assert results["hit_at_k"] == 1.0
    assert results["mrr"] == 1.0
    assert results["grounding_rate"] == 0.5
    assert results["faithfulness"] == 0.5
    assert results["per_question"][0]["refused"] is True
    assert results["per_question"][1]["refused"] is False


def test_run_eval_handles_zero_denominators_for_refusal_metrics(tmp_path):
    answerable_only = _write_golden(tmp_path, [_item("q1")], name="ans.jsonl")
    ans_results = run_eval(
        answerable_only,
        _FakeStore([_hit("corpus/a.pdf", 2)]),
        _FakeEmbedder(),
        _FakeClient(),
        "m",
        k=5,
    )
    assert ans_results["refusal_accuracy"] is None
    assert ans_results["false_refusal_rate"] == 0.0
    ans_md = render_markdown(ans_results, "m", {"a.pdf": 1})
    assert "| Refusal accuracy | **n/a** |" in ans_md

    unanswerable_only = _write_golden(tmp_path, [_refusal_item("q41")], name="ref.jsonl")
    ref_results = run_eval(
        unanswerable_only,
        _FakeStore([_hit("corpus/a.pdf", 9, text="unrelated", score=0.4)]),
        _FakeEmbedder(),
        _FakeClient(answers=[REFUSAL], judges=[]),
        "m",
        k=5,
    )
    assert ref_results["n_answerable"] == 0
    assert ref_results["n_unanswerable"] == 1
    assert ref_results["hit_at_k"] == 0.0
    assert ref_results["mrr"] == 0.0
    assert ref_results["grounding_rate"] == 0.0
    assert ref_results["faithfulness"] is None
    assert ref_results["refusal_accuracy"] == 1.0
    assert ref_results["false_refusal_rate"] is None
    ref_md = render_markdown(ref_results, "m", {"a.pdf": 1})
    assert "| False refusal rate | **n/a** |" in ref_md


# --- call pacing ---------------------------------------------------------------

def test_run_eval_paces_consecutive_llm_calls(tmp_path, monkeypatch):
    golden = _write_golden(tmp_path, [_item("q1"), _item("q2")])
    store = _FakeStore([[_hit()], [_hit()]])

    clock = [100.0]
    sleeps = []
    call_starts = []

    def fake_monotonic():
        return clock[0]

    def fake_sleep(seconds):
        sleeps.append(seconds)
        clock[0] += seconds

    monkeypatch.setenv("EVAL_MIN_INTERVAL_SECONDS", "3.2")
    monkeypatch.setattr(run_eval_module.time, "monotonic", fake_monotonic)
    monkeypatch.setattr(run_eval_module.time, "sleep", fake_sleep)

    class _TimedClient(_FakeClient):
        def create(self, **kwargs):
            call_starts.append(clock[0])
            clock[0] += 0.5
            return super().create(**kwargs)

    client = _TimedClient(
        answers=["Answer [1].", "Answer [1]."],
        judges=["SCORE 3 supported", "SCORE 3 supported"],
    )

    run_eval(golden, store, _FakeEmbedder(), client, "m", k=5)

    assert len(call_starts) == 4
    gaps = [later - earlier for earlier, later in zip(call_starts, call_starts[1:])]
    assert gaps == pytest.approx([3.2, 3.2, 3.2])
    assert sleeps == pytest.approx([2.7, 2.7, 2.7])


def test_run_eval_zero_interval_does_not_sleep(tmp_path, monkeypatch):
    golden = _write_golden(tmp_path, [_item("q1"), _item("q2")])
    store = _FakeStore([[_hit()], [_hit()]])
    sleeps = []
    monkeypatch.setenv("EVAL_MIN_INTERVAL_SECONDS", "0")
    monkeypatch.setattr(
        run_eval_module.time, "sleep", lambda seconds: sleeps.append(seconds)
    )
    client = _FakeClient(
        answers=["Answer [1].", "Answer [1]."],
        judges=["SCORE 3 supported", "SCORE 3 supported"],
    )

    run_eval(golden, store, _FakeEmbedder(), client, "m", k=5)

    assert sleeps == []


# --- markdown ------------------------------------------------------------------

def test_render_markdown_reports_headline_values_and_unparsed_count(tmp_path):
    golden = _write_golden(tmp_path, [_item("q1"), _item("q2")])
    store = _FakeStore([
        [_hit("corpus/a.pdf", 2)],
        [_hit("corpus/a.pdf", 9, text="unrelated", score=0.4)],
    ])
    results = run_eval(golden, store, _FakeEmbedder(),
                       _FakeClient(answers=["Answer [1].", "Answer [1]."],
                                   judges=["SCORE 3 supported", "SCORE 3 supported"]),
                       "m", k=5)

    markdown = render_markdown(results, "m", {"a.pdf": 40, "b.pdf": 60})

    assert "Retrieval hit@5" in markdown
    assert "50.0%" in markdown
    assert "| MRR | **0.500** |" in markdown
    assert "Citation points at the gold page" in markdown
    assert "| Faithfulness (LLM judge, 0–1) | **1.00** |" in markdown
    assert "100 chunks across the golden files (a.pdf: 40; b.pdf: 60)" in markdown
    assert "| Judge replies unparsed | 0 |" in markdown
    assert "retrieval: vector" in markdown


def test_render_markdown_names_the_hybrid_retrieval_mode(tmp_path):
    golden = _write_golden(tmp_path, [_item("q1")])
    results = run_eval(golden, _FakeStore([_hit("corpus/a.pdf", 2)]),
                       _FakeEmbedder(), _FakeClient(), "m", k=5, hybrid=True)

    markdown = render_markdown(results, "m", {"a.pdf": 1}, hybrid=True)

    assert "retrieval: hybrid" in markdown
    assert "reranker: none" in markdown


def test_render_markdown_labels_evidence_and_strict_page_metrics(tmp_path):
    golden = _write_golden(tmp_path, [_item(page=2, phrase="authentication")])
    hits = [_hit("corpus/a.pdf", 9, text="Authen-\ntication is required.")]
    results = run_eval(golden, _FakeStore(hits), _FakeEmbedder(), _FakeClient(), "m", k=5)

    markdown = render_markdown(results, "m", {"a.pdf": 1})

    assert "Evidence hit@5" in markdown
    assert "Evidence MRR" in markdown
    assert "Citation contains evidence" in markdown
    assert "(strict: exact gold page)" in markdown
    assert "evidence phrase" in markdown


def test_render_markdown_surfaces_unparsed_judge_replies(tmp_path):
    golden = _write_golden(tmp_path, [_item(page=2)])
    client = _FakeClient(judges=["no verdict"])
    results = run_eval(golden, _FakeStore([_hit("corpus/a.pdf", 2)]),
                       _FakeEmbedder(), client, "m", k=5)

    markdown = render_markdown(results, "m", {"a.pdf": 1})

    assert "| Judge replies unparsed | 1 |" in markdown
    assert "could not be parsed" in markdown
    assert "| q1 | yes | 1 | yes | - |" in markdown


def test_render_markdown_includes_refusal_metrics_and_rows(tmp_path):
    golden = _write_golden(tmp_path, [_item("q1"), _refusal_item("q41")])
    store = _FakeStore([
        [_hit("corpus/a.pdf", 2)],
        [_hit("corpus/a.pdf", 9, text="unrelated", score=0.4)],
    ])
    client = _FakeClient(
        answers=["Answer [1].", REFUSAL],
        judges=["SCORE 3 supported"],
    )
    results = run_eval(golden, store, _FakeEmbedder(), client, "m", k=5)

    markdown = render_markdown(results, "m", {"a.pdf": 1})

    assert "| Refusal accuracy | **100.0%** |" in markdown
    assert "| False refusal rate | **0.0%** |" in markdown
    assert "questions: 2 (1 answerable, 1 unanswerable)" in markdown
    assert "| q41 | - | - | - | - | - | - | - | yes | yes |" in markdown


# --- preflight / main ----------------------------------------------------------

class _PreflightStore:
    def __init__(self, total, counts=None):
        self.total = total
        self.counts = counts or {}

    def count(self):
        return self.total

    def count_for_file(self, name):
        return self.counts.get(name, 0)


def _full_golden(tmp_path, count=EXPECTED_ITEMS):
    items = [
        _item(f"q{i:02d}", file="corpus/a.pdf" if i % 2 else "corpus/b.pdf")
        for i in range(1, count + 1)
    ]
    return _write_golden(tmp_path, items)


def test_preflight_rejects_an_empty_store(tmp_path):
    golden = _full_golden(tmp_path)

    problems = preflight(golden, _PreflightStore(0))

    assert problems == [f"store is empty; {INGEST_HINT}"]
    assert "make up && make ingest" in problems[0]


def test_preflight_rejects_a_short_golden_set(tmp_path):
    golden = _full_golden(tmp_path, count=EXPECTED_ITEMS - 1)
    store = _PreflightStore(100, {"a.pdf": 50, "b.pdf": 50})

    problems = preflight(golden, store)

    assert any(
        f"{EXPECTED_ITEMS - 1} item(s), expected {EXPECTED_ITEMS}" in problem
        for problem in problems
    )


def test_preflight_rejects_a_golden_file_with_no_chunks(tmp_path):
    golden = _full_golden(tmp_path)
    store = _PreflightStore(100, {"a.pdf": 100, "b.pdf": 0})

    problems = preflight(golden, store)

    assert any("no chunks in the store for b.pdf" in problem for problem in problems)


def test_main_fails_fast_without_an_api_key(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    settings = SimpleNamespace(llm_api_key="", llm_key_env="OLLAMA_API_KEY",
                               database_url="x", model="m", top_k=5)
    monkeypatch.setattr("ragchat.config.load_settings", lambda: settings)

    assert main(["run_eval"]) == 1
    assert "OLLAMA_API_KEY" in capsys.readouterr().err
    assert not (tmp_path / "eval/report.json").exists()
    assert not (tmp_path / "eval/report.md").exists()


def test_main_writes_no_report_when_preflight_fails(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "eval").mkdir()
    (tmp_path / "eval/golden.jsonl").write_text("", encoding="utf-8")
    settings = SimpleNamespace(llm_api_key="key", llm_key_env="OLLAMA_API_KEY",
                               database_url="x", model="m", top_k=5)
    monkeypatch.setattr("ragchat.config.load_settings", lambda: settings)
    monkeypatch.setattr("ragchat.eval.run_eval.Store", lambda url: _PreflightStore(0))

    with pytest.raises(SystemExit) as exc_info:
        main(["run_eval"])
    assert exc_info.value.code != 0
    assert "make up && make ingest" in capsys.readouterr().err
    assert not (tmp_path / "eval/report.json").exists()
    assert not (tmp_path / "eval/report.md").exists()


def test_main_exits_with_a_hint_when_the_database_is_unreachable(
        monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "eval").mkdir()
    (tmp_path / "eval/golden.jsonl").write_text("", encoding="utf-8")
    settings = SimpleNamespace(llm_api_key="key", llm_key_env="OLLAMA_API_KEY",
                               database_url="x", model="m", top_k=5)
    monkeypatch.setattr("ragchat.config.load_settings", lambda: settings)

    class _UnreachableStore:
        def count(self):
            raise psycopg.OperationalError("connection refused")

    monkeypatch.setattr("ragchat.eval.run_eval.Store", lambda url: _UnreachableStore())

    with pytest.raises(SystemExit) as exc_info:
        main(["run_eval"])
    assert exc_info.value.code != 0
    err = capsys.readouterr().err
    assert "make up && make ingest" in err
    assert "Traceback" not in err
    assert not (tmp_path / "eval/report.json").exists()
    assert not (tmp_path / "eval/report.md").exists()


def test_main_runs_full_eval_and_writes_reports_with_refusal_metrics(
    monkeypatch, tmp_path, capsys
):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "eval").mkdir()
    answerable = [
        _item(
            f"q{i:02d}",
            file="corpus/a.pdf" if i % 2 else "corpus/b.pdf",
            page=2,
            phrase="eight characters",
        )
        for i in range(1, 41)
    ]
    unanswerable = [_refusal_item(f"q{i:02d}") for i in range(41, 49)]
    _write_golden(tmp_path / "eval", answerable + unanswerable, name="golden.jsonl")

    settings = SimpleNamespace(
        llm_api_key="test-key",
        llm_key_env="OPENROUTER_API_KEY",
        database_url="x",
        model="fake-model",
        top_k=5,
        rerank_enabled=False,
        hybrid_enabled=False,
    )
    monkeypatch.setattr("ragchat.config.load_settings", lambda: settings)

    class _MainStore(_FakeStore):
        def count(self):
            return 100

        def count_for_file(self, name):
            return 50

    batches = [
        [_hit("corpus/a.pdf" if i % 2 else "corpus/b.pdf", 2)]
        for i in range(1, 41)
    ] + [
        [_hit("corpus/a.pdf", 9, text="unrelated", score=0.3)]
        for _ in range(41, 49)
    ]
    answers = [REFUSAL] + ["Answer [1]."] * 39 + [REFUSAL] * 7 + ["Guessed answer."]
    judges = ["SCORE 0 refused"] + ["SCORE 3 supported"] * 39
    client = _FakeClient(answers=answers, judges=judges)

    monkeypatch.setattr("ragchat.eval.run_eval.Store", lambda url: _MainStore(batches))
    monkeypatch.setattr("ragchat.eval.run_eval.Embedder", _FakeEmbedder)
    monkeypatch.setattr("ragchat.llm.make_client", lambda s: client)

    assert main(["run_eval"]) == 0

    report_json = json.loads((tmp_path / "eval/report.json").read_text(encoding="utf-8"))
    report_md = (tmp_path / "eval/report.md").read_text(encoding="utf-8")
    stdout_summary = json.loads(capsys.readouterr().out)

    assert report_json["n"] == 48
    assert report_json["n_answerable"] == 40
    assert report_json["n_unanswerable"] == 8
    assert report_json["hit_at_k"] == 1.0
    assert report_json["refusal_accuracy"] == 0.875
    assert report_json["false_refusal_rate"] == 0.025
    assert report_json["faithfulness"] == round(39 / 40, 3)
    assert len(report_json["per_question"]) == 48
    assert stdout_summary["refusal_accuracy"] == 0.875
    assert stdout_summary["false_refusal_rate"] == 0.025
    assert client.answers == []
    assert client.judges == []
    assert "questions: 48 (40 answerable, 8 unanswerable)" in report_md
    assert "| Refusal accuracy | **87.5%** |" in report_md
    assert "| False refusal rate | **2.5%** |" in report_md
    assert "| q48 | - | - | - | - | - | - | - | yes | no |" in report_md
