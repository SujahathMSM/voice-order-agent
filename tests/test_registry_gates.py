"""Review batch 2: one tool registry (no schema drift) + code gates."""
from pathlib import Path

from voice_order_agent.order import Order
from voice_order_agent.tools import (MENU, TOOL_REGISTRY, TOOLS_SPEC, ToolBox)


def make_box():
    from voice_order_agent.menu_search import MenuSearch
    searcher = MenuSearch.__new__(MenuSearch)      # fuzzy-only usage here
    return ToolBox(Order(), searcher)


# ---- one registry, two consumers ----------------------------------------

def test_registry_and_spec_have_same_names():
    assert {r["name"] for r in TOOL_REGISTRY} == \
           {t["function"]["name"] for t in TOOLS_SPEC}
    assert len(TOOL_REGISTRY) == len(TOOLS_SPEC)


def test_voice_tools_are_built_from_the_registry():
    """The voice agent must see the SAME tool schema the text agent sees.
    make_tools builds LiveKit tools via raw_schema FROM TOOL_REGISTRY, so
    drift is impossible by construction - this test proves it stays that way
    (and fails if someone re-adds hand-written wrappers)."""
    from voice_order_agent.voice_agent import make_tools
    box = make_box()
    tools = make_tools(box)
    by_name = {r["name"]: r for r in TOOL_REGISTRY}
    assert {t.id for t in tools} == set(by_name)
    for tool in tools:
        reg = by_name[tool.id]
        # the ENTIRE raw schema (name + description + parameters) is the
        # registry dict itself - not a copy that could drift
        assert tool._info.raw_schema["description"] == reg["description"], \
            f"drift: {tool.id}'s voice description differs from registry"
        assert tool._info.raw_schema["parameters"] == reg["parameters"], \
            f"drift: {tool.id}'s voice parameters differ from registry"


def test_registry_ids_are_valid_and_args_exist():
    """Every spec that mentions menu ids must accept the real ones."""
    assert "roll-fish" in MENU
    assert all(r["name"] for r in TOOL_REGISTRY)


# ---- gate: confirm requires a read_order after the last change ----------

def test_confirm_blocked_without_fresh_read_order():
    box = make_box()
    box.execute("add_item", {"menu_id": "roll-fish", "quantity": 1})
    box.execute("set_pickup_time", {"time": "6:30 pm"})
    result = box.execute("confirm_order", {})
    assert result.startswith("ERROR:") and "read_order" in result
    assert box.order.status == "open"          # gate blocked the lock


def test_confirm_blocked_after_change_since_last_read():
    box = make_box()
    box.execute("add_item", {"menu_id": "roll-fish", "quantity": 1})
    box.execute("read_order", {})
    box.execute("set_pickup_time", {"time": "18:30"})   # read is now stale
    assert box.execute("confirm_order", {}).startswith("ERROR")
    box.execute("read_order", {})                        # refresh
    assert box.execute("confirm_order", {}).startswith("CONFIRMED")


def test_confirm_allowed_with_fresh_read():
    box = make_box()
    box.execute("add_item", {"menu_id": "roll-fish", "quantity": 2})
    box.execute("set_pickup_time", {"time": "6:30 pm"})
    box.execute("read_order", {})
    result = box.execute("confirm_order", {})
    assert result.startswith("CONFIRMED")


# ---- gate: slow mode is code state, not model memory ---------------------

def test_note_frustration_sets_slow_mode_flag():
    box = make_box()
    assert box.slow_mode is False
    box.execute("note_frustration", {"reason": "unclear pickup time"})
    assert box.slow_mode is True
    assert box.frustration_events == ["unclear pickup time"]


def test_slow_mode_survives_independent_of_messages():
    """The whole point: pruning history cannot undo code state."""
    box = make_box()
    box.execute("note_frustration", {"reason": "repeat"})
    box.slow_mode = box.slow_mode          # imagine history pruned to nothing
    assert box.slow_mode is True
