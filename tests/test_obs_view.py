"""Filtering events by customer and project, and totalling their spend."""

from decimal import Decimal

from sample_ai_api_unified import obs_view
from sample_ai_api_unified.obs_view import ANY, UNTAGGED


def call(customer, project, usd, *, error=False, model="claude-haiku-5-5"):
    """The events one provider call logs, with optional caller tags."""
    tags = {}
    if customer:
        tags["tag_customer_id"] = customer
    if project:
        tags["tag_project_name"] = project
    stamp = {"logged_at": "2026-12-10T12:00:00-08:00"}
    finish = (
        {"event_name": obs_view.ERROR, "error_type": "AiProviderRequestError", "status_code": 429}
        if error
        else {"event_name": obs_view.OUTPUT, "input_token_count": 10, "output_token_count": 5}
    )
    return [
        {
            "event_name": obs_view.INPUT,
            "model_name": model,
            "prompt_char_count": 12,
            **tags,
            **stamp,
        },
        {**finish, "model_name": model, **tags, **stamp},
        {
            "event_name": obs_view.CALL_COST,
            "model": model,
            "usd_cost": usd,
            "input_tokens": 10,
            "output_tokens": 0 if error else 5,
            "outcome": "error" if error else "ok",
            **tags,
            **stamp,
        },
        # The request total repeats the call's dollars.
        {
            "event_name": obs_view.REQUEST_COST,
            "total_usd": usd,
            "served_by": f"claude:{model}",
            **tags,
            **stamp,
        },
    ]


EVENTS = (
    call("cus_acme", "support-bot", "0.0010")
    + call("cus_acme", "doc-search", "0.0020")
    + call("cus_globex", "support-bot", "0.0004", error=True)
    + call("", "", "0.0001")
)


def picked(customer=ANY, project=ANY):
    filters = {"customer_id": customer, "project_name": project}
    return [e for e in EVENTS if obs_view.matches(e, filters)]


def test_each_tag_filters_on_its_own():
    assert obs_view.overall(picked("cus_acme")).calls == 2
    assert obs_view.overall(picked(project="support-bot")).calls == 2
    assert obs_view.overall(picked("cus_acme", "support-bot")).calls == 1
    assert obs_view.overall(picked("cus_globex", "doc-search")).calls == 0


def test_untagged_matches_only_events_without_the_tag():
    assert obs_view.overall(picked(UNTAGGED)).usd == Decimal("0.0001")
    assert obs_view.overall(picked(project=UNTAGGED)).calls == 1


def test_spend_counts_call_costs_once_and_ignores_request_totals():
    total = obs_view.overall(EVENTS)
    assert total.usd == Decimal("0.0035")
    assert total.calls == 4
    assert total.errors == 1
    assert total.input_tokens == 40
    assert total.output_tokens == 15


def test_totals_by_customer_and_by_project():
    by_customer = obs_view.totals_by(EVENTS, "customer_id")
    assert by_customer["cus_acme"].usd == Decimal("0.0030")
    assert by_customer["cus_globex"].errors == 1
    assert by_customer[""].calls == 1
    by_project = obs_view.totals_by(picked("cus_acme"), "project_name")
    assert set(by_project) == {"support-bot", "doc-search"}


def test_event_kinds():
    kinds = {
        kind: [e["event_name"] for e in EVENTS if obs_view.of_kind(e, kind)]
        for kind, _ in obs_view.KINDS
    }
    assert set(kinds["calls"]) == {obs_view.INPUT, obs_view.OUTPUT, obs_view.ERROR}
    assert set(kinds["cost"]) == {obs_view.CALL_COST, obs_view.REQUEST_COST}
    assert kinds["errors"] == [obs_view.ERROR, obs_view.CALL_COST]
    assert len(kinds["all"]) == len(EVENTS)


def test_jq_filter_matches_the_screen_filters():
    assert obs_view.jq_filter({"customer_id": ANY, "project_name": ANY}) == "."
    assert (
        obs_view.jq_filter({"customer_id": "cus_acme", "project_name": UNTAGGED})
        == 'select(.tag_customer_id == "cus_acme" and .tag_project_name == null)'
    )


def test_render_shows_both_spend_tables_and_the_filtered_events(tmp_path):
    text = obs_view.render(
        EVENTS,
        {"customer_id": ANY, "project_name": "support-bot"},
        "all",
        jsonl=tmp_path / "events.jsonl",
        warnings=["Cost events are off."],
    )
    assert "Cost events are off." in text
    assert "Spend by customer" in text and "Spend by project" in text
    assert "cus_acme" in text and "cus_globex" in text
    # doc-search spend is filtered out.
    assert "$0.002000" not in text
    assert "[red]" in text  # the failed call
    assert "jq -c" in text and ".tag_project_name ==" in text


def test_render_explains_an_empty_result():
    text = obs_view.render([], {"customer_id": "cus_acme", "project_name": ANY}, "all")
    assert "No events match" in text
    assert "customer cus_acme · any project" in text


def test_seen_values_keeps_first_seen_order():
    assert obs_view.seen_values(EVENTS, "customer_id") == ["cus_acme", "cus_globex"]


def test_event_line_names_the_model_of_a_request():
    request = EVENTS[3]
    line = obs_view.event_line(request, False, obs_view.column_widths([request]))
    assert "claude-haiku-5-5" in line and "claude:claude" not in line


def test_a_stopped_stream_is_marked_estimated():
    """A stream stopped early has no usage from the provider, so the library
    prices the tokens it estimates and marks the cost estimated."""
    call_cost, request_cost = (dict(event) for event in call("cus_acme", "bot", "0.0003")[2:])
    call_cost["estimated"] = True
    request_cost["estimated_calls"] = 1
    assert obs_view.detail(call_cost) == "$0.000300 (estimated: the stream stopped early)"
    assert obs_view.detail(request_cost) == "total $0.000300 (1 estimated)"
    total = obs_view.overall(EVENTS + [call_cost])
    assert total.estimated == 1
    text = obs_view.render(EVENTS + [call_cost], {"customer_id": ANY, "project_name": ANY}, "all")
    assert "(1 estimated)" in text
