"""The classification runner and renderer, driven with fakes (no network)."""

from decimal import Decimal

import pytest
from rich.text import Text

pytest.importorskip("ai_api_unified")

from classify_fakes import FakeClassifier, FakeDescriber, QuotaError, result  # noqa: E402

from sample_ai_api_unified import classify  # noqa: E402
from sample_ai_api_unified.classification_cases import (  # noqa: E402
    CASES,
    CASES_BY_KEY,
    Item,
    own_text_item,
)


def plain(markup: str) -> str:
    return Text.from_markup(markup).plain


@pytest.fixture(autouse=True)
def fresh_descriptions():
    classify.clear_description_cache()
    yield
    classify.clear_description_cache()


@pytest.fixture()
def fakes(monkeypatch):
    """Route the runner's two client builders to fakes."""
    built = {"classifiers": {}, "models": {}, "describer": FakeDescriber()}

    def build_classifier(engine, model):
        built["models"][engine] = model
        client = built["classifiers"].get(engine) or FakeClassifier(model_name=model or "fake")
        built["classifiers"].setdefault(engine, client)
        return client

    monkeypatch.setattr(classify, "build_classifier", build_classifier)
    monkeypatch.setattr(classify, "build_describer", lambda: built["describer"])
    return built


# ── cases ────────────────────────────────────────────────────────────


@pytest.mark.parametrize("case", CASES, ids=[case.key for case in CASES])
def test_every_case_is_a_valid_question(case):
    assert case.question.strip() and case.items
    if case.kind == "predicate":
        assert case.options == ()
    else:
        values = [option.value for option in case.options]
        assert len(values) >= 2 and len(set(values)) == len(values)
    assert len({item.label for item in case.items}) == len(case.items)
    for item in case.items:
        assert bool(item.text) != bool(item.image), item.label
        if item.image:
            assert item.image_path.is_file(), item.image
    assert bool(case.describe) == case.has_images


def test_cases_cover_every_question_kind_with_text_and_pictures():
    kinds = {(case.kind, case.has_images) for case in CASES}
    assert {kind for kind, _ in kinds} == {"choice", "predicate", "score"}
    assert (True in {pictures for _, pictures in kinds}) and (False in {p for _, p in kinds})


# ── engines ──────────────────────────────────────────────────────────


def test_gemini_decisions_needs_the_api_key_even_with_a_service_account(monkeypatch):
    monkeypatch.setenv("GOOGLE_AUTH_METHOD", "service_account")
    monkeypatch.setenv("GOOGLE_GEMINI_API_KEY", "")
    assert classify.engine_unready("google-gemini-decisions") == "needs GOOGLE_GEMINI_API_KEY"
    monkeypatch.setenv("GOOGLE_GEMINI_API_KEY", "key")
    assert classify.engine_unready("google-gemini-decisions") is None


def test_default_engine_is_the_first_with_credentials(monkeypatch):
    for key in ("GOOGLE_GEMINI_API_KEY", "OPENAI_API_KEY", "TYPESAFE_API_KEY"):
        monkeypatch.setenv(key, "")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "key")
    assert classify.pick_default_engine() == "claude"
    monkeypatch.setenv("TYPESAFE_API_KEY", "key")
    assert classify.pick_default_engine() == "jev"
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    monkeypatch.setenv("TYPESAFE_API_KEY", "")
    assert classify.pick_default_engine() is None


# ── running a case ───────────────────────────────────────────────────


def test_choice_case_answers_every_item_with_probabilities_and_cost(fakes):
    case = CASES_BY_KEY["statement"]
    run = classify.run_case(case, list(case.items), "fake-engine", "fake-1")
    assert [o.item for o in run.outcomes] == list(case.items)
    assert all(o.result.choice == "groceries" for o in run.outcomes)
    assert all(o.usd == Decimal("0.0001") for o in run.outcomes)
    text = plain(classify.render_run(run))
    assert "groceries" in text and "90%" in text and "█" in text
    assert f"{len(case.items)}/{len(case.items)} answered" in text
    assert "classifier $0.000700" in text


def test_predicate_and_score_render_their_own_shapes(fakes):
    pager = CASES_BY_KEY["pager"]
    text = plain(classify.render_run(classify.run_case(pager, list(pager.items), "e", "m")))
    assert "yes" in text and "75%" in text
    pump = CASES_BY_KEY["pump"]
    text = plain(classify.render_run(classify.run_case(pump, list(pump.items), "e", "m")))
    assert "healthy ───────────────────● stop now" in text and "stop now (1.00)" in text


def test_structured_output_answers_are_marked_hard(fakes):
    fakes["classifiers"]["claude"] = FakeClassifier(native=False)
    case = CASES_BY_KEY["sarcasm"]
    text = plain(classify.render_run(classify.run_case(case, list(case.items), "claude", "m")))
    assert "(hard answer)" in text
    assert "The Decisions engines and Jev report probabilities." in text


def test_an_engine_without_the_question_kind_is_skipped(fakes):
    fakes["classifiers"]["jev"] = FakeClassifier(kinds=("choice",))
    case = CASES_BY_KEY["sarcasm"]
    run = classify.run_case(case, list(case.items), "jev", "jev-latest")
    assert run.skipped == "answers pick-one questions only"
    assert "jev answers pick-one questions only." in plain(classify.render_run(run))


def test_one_failing_item_does_not_stop_the_others(fakes):
    def answer(kind, text, options):
        if "anvil" in text:
            raise QuotaError("out of credits")
        return result("predicate", probability=0.9, confidence=0.9)

    fakes["classifiers"]["e"] = FakeClassifier(answer)
    case = CASES_BY_KEY["cat"]
    run = classify.run_case(case, list(case.items), "e", "m")
    errors = [o for o in run.outcomes if o.error is not None]
    assert [o.item.label for o in errors] == ["anvil"]
    text = plain(classify.render_run(run))
    assert "The provider refused the request (HTTP 429, quota_exhausted): out of credits" in text
    assert f"{len(case.items) - 1}/{len(case.items)} answered" in text


def test_own_text_is_one_item():
    item = own_text_item("  Is this thing on?  ")
    assert item == Item("your text", text="Is this thing on?")


# ── pictures ─────────────────────────────────────────────────────────


def test_pictures_are_described_once_and_the_description_is_classified(fakes):
    case = CASES_BY_KEY["traffic"]
    run = classify.run_case(case, list(case.items), "e", "m")
    describer = fakes["describer"]
    assert describer.calls == len(case.items)
    classified = [text for _, text in fakes["classifiers"]["e"].calls]
    assert classified == [describer.text] * len(case.items)
    assert all(o.description.usd == Decimal("0.002") for o in run.outcomes)
    text = plain(classify.render_run(run))
    assert "seen: Three lamps; the top one is lit red." in text
    assert "describing pictures" in text
    # A second run reuses the descriptions for free.
    again = classify.run_case(case, list(case.items), "e", "m")
    assert describer.calls == len(case.items)
    assert all(o.description.usd == Decimal(0) for o in again.outcomes)


def test_a_picture_that_cannot_be_described_is_an_item_error(fakes):
    fakes["describer"].fail = True
    case = CASES_BY_KEY["fuel"]
    run = classify.run_case(case, list(case.items), "e", "m")
    assert all("the describer is down" in str(o.error) for o in run.outcomes)
    assert fakes["classifiers"]["e"].calls == []


# ── comparing engines ────────────────────────────────────────────────


def test_compare_runs_every_ready_engine_and_counts_agreement(fakes, monkeypatch):
    monkeypatch.setattr(
        classify,
        "engine_unready",
        lambda selector: "no OpenAI credentials" if "openai" in selector else None,
    )

    def disagree(kind, text, options):
        return result("predicate", probability=0.1 if "anvil" in text else 0.9)

    fakes["classifiers"]["claude"] = FakeClassifier(disagree, native=False)
    fakes["classifiers"]["jev"] = FakeClassifier(kinds=("choice",))
    case = CASES_BY_KEY["cat"]
    runs = classify.compare_case(case, list(case.items), "claude", "claude-sonnet-5-5")
    assert [run.engine for run in runs] == list(classify.COMPARE_ENGINES)
    assert fakes["models"]["claude"] == "claude-sonnet-5-5"
    assert fakes["models"]["google-gemini-decisions"] == "gemini-decision-1"
    text = plain(classify.render_compare(case, runs))
    assert f"Engines agree on {len(case.items) - 1} of {len(case.items)} items." in text
    assert "openai-decisions (no OpenAI credentials)" in text
    assert "jev (answers pick-one questions only)" in text
    assert "yes (hard)" in text and "yes 75%" in text


def test_compare_shows_an_engine_that_failed_every_item_once(fakes, monkeypatch):
    monkeypatch.setattr(classify, "engine_unready", lambda selector: None)

    def broke(kind, text, options):
        raise QuotaError("no credits remaining")

    fakes["classifiers"]["openai"] = FakeClassifier(broke)
    case = CASES_BY_KEY["decade"]
    text = plain(
        classify.render_compare(case, classify.compare_case(case, list(case.items), "", ""))
    )
    assert text.count("no credits remaining") == 1
    assert "openai failed: The provider refused the request (HTTP 429, quota_exhausted)" in text


def test_compare_describes_each_picture_once_for_every_engine(fakes, monkeypatch):
    monkeypatch.setattr(classify, "engine_unready", lambda selector: None)
    case = CASES_BY_KEY["chart"]
    classify.compare_case(case, list(case.items), "", "")
    assert fakes["describer"].calls == len(case.items)


# ── helpers ──────────────────────────────────────────────────────────


def test_bars_scales_and_money():
    assert classify.bar(0.5, 4) == "██  "
    assert classify.bar(1.5, 4) == "████"
    assert classify.bar(0.0625, 2) == "▏ "
    assert classify.scale(0.0, 5) == "●────"
    assert classify.scale(1.0, 5) == "────●"
    assert classify.money(None) == "unpriced"
    assert classify.money(Decimal("0.0000126")) == "$0.000013"
    assert classify.money(Decimal("0.25")) == "$0.2500"


def test_every_call_has_a_deadline(fakes):
    case = CASES_BY_KEY["spice"]
    classify.run_case(case, list(case.items), "e", "m")
    timeouts = fakes["classifiers"]["e"].timeouts
    assert timeouts == [classify.CLASSIFY_TIMEOUT_SECONDS] * len(case.items)


def test_an_engine_without_per_call_timeouts_runs_without_one():
    from ai_api_unified import AiProviderCapabilityUnsupportedError

    seen = []

    def call(**deadline):
        seen.append(deadline)
        if deadline:
            raise AiProviderCapabilityUnsupportedError("boto3 has no per-call timeout")
        return "answered"

    assert classify.with_deadline(call, 5.0) == "answered"
    assert seen == [{"request_timeout_seconds": 5.0}, {}]
