"""Caller tags: the configured lists, the picks, and tagging the library's calls."""

import asyncio
from concurrent.futures import ThreadPoolExecutor

import pytest
from dotenv import dotenv_values

from sample_ai_api_unified import call_tags, paths
from sample_ai_api_unified.call_tags import CUSTOMER, PROJECT

pytest.importorskip("ai_api_unified.middleware")
if not call_tags.supported():
    pytest.skip("needs ai-api-unified 4.11 caller tags", allow_module_level=True)

from ai_api_unified.middleware import get_observability_context  # noqa: E402


@pytest.fixture(autouse=True)
def env_file(monkeypatch, tmp_path):
    monkeypatch.setattr(paths, "ENV_PATH", tmp_path / ".env")


def tags_now() -> dict:
    return dict(get_observability_context().tags)


def test_parse_values_trims_and_drops_blanks_and_repeats():
    assert call_tags.parse_values(" a, b ,, a,c ") == ("a", "b", "c")


def test_values_default_to_the_two_mocks_until_a_list_is_set(monkeypatch):
    monkeypatch.delenv("SAMPLE_CUSTOMER_IDS")
    assert call_tags.values(CUSTOMER) == ("cus_acme", "cus_globex")
    monkeypatch.setenv("SAMPLE_CUSTOMER_IDS", "")
    assert call_tags.values(CUSTOMER) == ()


def test_current_ignores_a_value_the_list_does_not_hold(monkeypatch):
    monkeypatch.setenv("SAMPLE_CUSTOMER_ID", "cus_gone")
    assert call_tags.current(CUSTOMER) is None
    call_tags.select(CUSTOMER, "cus_acme")
    assert call_tags.current(CUSTOMER) == "cus_acme"


def test_saving_a_list_without_the_pick_clears_the_pick():
    call_tags.select(PROJECT, "doc-search")
    call_tags.save_values(PROJECT, ("support-bot", "billing"))
    assert call_tags.values(PROJECT) == ("support-bot", "billing")
    assert call_tags.current(PROJECT) is None
    saved = dotenv_values(paths.ENV_PATH)
    assert saved["SAMPLE_PROJECTS"] == "support-bot,billing"
    assert saved["SAMPLE_PROJECT"] == ""


def test_saving_a_list_with_the_pick_keeps_it():
    call_tags.select(CUSTOMER, "cus_acme")
    call_tags.save_values(CUSTOMER, ("cus_acme", "cus_initech"))
    assert call_tags.current(CUSTOMER) == "cus_acme"


def test_check_value_uses_the_library_rules():
    assert call_tags.check_value(CUSTOMER, "cus_acme") is None
    assert "128" in call_tags.check_value(CUSTOMER, "x" * 200)


def test_current_tags_holds_only_the_picks():
    assert call_tags.current_tags() == {}
    call_tags.select(CUSTOMER, "cus_globex")
    assert call_tags.current_tags() == {"customer_id": "cus_globex"}
    call_tags.select(PROJECT, "support-bot")
    assert call_tags.current_tags() == {"customer_id": "cus_globex", "project_name": "support-bot"}


def test_bind_without_picks_returns_the_work_unchanged():
    def work():
        return 1

    assert call_tags.bind(work) is work


def test_bind_tags_a_thread_call_with_the_picks_made_when_bound():
    call_tags.select(CUSTOMER, "cus_acme")
    call_tags.select(PROJECT, "doc-search")
    bound = call_tags.bind(tags_now)
    # A pick changed after the action started does not relabel it.
    call_tags.select(CUSTOMER, "cus_globex")
    with ThreadPoolExecutor(1) as pool:
        seen = pool.submit(bound).result()
    assert seen["customer_id"] == "cus_acme"
    assert seen["project_name"] == "doc-search"
    assert "customer_id" not in tags_now()


def test_bind_tags_a_coroutine_and_an_async_function():
    call_tags.select(PROJECT, "support-bot")

    async def read():
        return tags_now()

    assert asyncio.run(call_tags.bind(read()))["project_name"] == "support-bot"
    assert asyncio.run(call_tags.bind(read)())["project_name"] == "support-bot"


def test_set_context_keeps_the_tags_already_in_context():
    from ai_api_unified.middleware import reset_observability_context

    with call_tags.tagged({"customer_id": "cus_acme"}):
        token = call_tags.set_context(caller_id="sample-app", tags={"screen": "classification"})
        try:
            assert tags_now() == {"customer_id": "cus_acme", "screen": "classification"}
            assert get_observability_context().caller_id == "sample-app"
        finally:
            reset_observability_context(token)
        assert tags_now() == {"customer_id": "cus_acme"}


def test_observed_restores_the_context_it_replaced():
    with call_tags.tagged({"customer_id": "cus_acme"}):
        before = get_observability_context()
        with call_tags.observed(workflow_id="classification", tags={"screen": "classification"}):
            assert tags_now() == {"customer_id": "cus_acme", "screen": "classification"}
            assert get_observability_context().workflow_id == "classification"
        assert get_observability_context() == before


def test_observed_restores_the_context_when_the_call_fails():
    before = get_observability_context()
    with pytest.raises(RuntimeError):
        with call_tags.observed(workflow_id="observability-demo"):
            raise RuntimeError("the provider failed")
    assert get_observability_context() == before


def test_propagate_carries_the_tags_into_pool_threads():
    with call_tags.tagged({"project_name": "doc-search"}):
        with ThreadPoolExecutor(3) as pool:
            plain = list(pool.map(lambda _i: tags_now(), range(3)))
            carried = list(pool.map(call_tags.propagate(lambda _i: tags_now()), range(3)))
    assert all("project_name" not in tags for tags in plain)
    assert all(tags["project_name"] == "doc-search" for tags in carried)
