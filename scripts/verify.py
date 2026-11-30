"""verify.py - the one-command end-to-end check for voice-order-agent.

Usage:
    uv run python scripts/verify.py            # everything (~1-2 min, small API cost)
    uv run python scripts/verify.py --offline  # tests + gates only (0 API cost)

What it proves, in order:
  1. the full test suite is green
  2. the code gates work on a fresh ToolBox (fresh-read-before-confirm, slow mode)
  3. a REAL text-agent conversation: order -> correction -> read-back -> confirm
  4. what the DB says matches what the conversation agreed
"""
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))   # running by file path: add project root ourselves


def step(title: str) -> None:
    print(f"\n=== {title} ===")


def run_tests() -> bool:
    step("1. test suite")
    result = subprocess.run([sys.executable, "-m", "pytest", "-q"],
                            cwd=ROOT)
    return result.returncode == 0


def run_gates() -> bool:
    """No LLM, no API: the data-layer gates on a fresh ToolBox."""
    step("2. code gates (offline)")
    from voice_order_agent.menu_search import MenuSearch
    from voice_order_agent.order import Order
    from voice_order_agent.tools import ToolBox

    searcher = MenuSearch.__new__(MenuSearch)
    box = ToolBox(Order(), searcher)
    ok = True

    # gate: confirm refuses without a fresh read_order
    box.execute("add_item", {"menu_id": "roll-fish", "quantity": 1})
    box.execute("set_pickup_time", {"time": "6:30 pm"})
    result = box.execute("confirm_order", {})
    if result.startswith("ERROR") and "read_order" in result:
        print("  fresh-read gate: OK (confirm refused until read)")
    else:
        print(f"  fresh-read gate: FAILED -> {result!r}")
        ok = False

    box.execute("read_order", {})
    result = box.execute("confirm_order", {})
    if result.startswith("CONFIRMED"):
        print("  confirm after read: OK")
    else:
        print(f"  confirm after read: FAILED -> {result!r}")
        ok = False

    # slow mode is code state
    box.execute("note_frustration", {"reason": "verify-script"})
    if box.slow_mode is True:
        print("  slow-mode state: OK")
    else:
        print("  slow-mode state: FAILED")
        ok = False

    # the merge + line ids survive a removal
    box2 = ToolBox(Order(), searcher)
    box2.execute("add_item", {"menu_id": "hopper-egg", "quantity": 1})
    box2.execute("add_item", {"menu_id": "hopper-egg", "quantity": 10})
    box2.execute("set_pickup_time", {"time": "18:30"})
    text = box2.execute("read_order", {})
    if "11 x" in text and "Line 1" in text:
        print("  merge (1+10=11) + line ids: OK")
    else:
        print(f"  merge/line ids: FAILED -> {text!r}")
        ok = False
    return ok


def run_live_conversation() -> bool:
    """A real conversation through the same rules+tools the voice agent runs.
    Costs a few cents of API. Uses a TEMP DB: your real orders.db stays clean."""
    step("3. live text-agent conversation (API)")
    from voice_order_agent.agent import OrderAgent
    from voice_order_agent.config import load_settings
    from voice_order_agent.store import OrderStore

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        store = OrderStore(db_path=Path(tmp) / "verify.db")
        agent = OrderAgent(load_settings(), store=store)

        turns = [
            "Two chicken kottu and one can of Coke, please",
            "Yes, that's everything",
            "Six thirty PM",
            "Actually, change the kottu to four",     # rule 15: replace, not add
            "Yes, that's right",
        ]
        for turn in turns:
            reply = agent.chat(turn)
            print(f"  caller> {turn}")
            print(f"  agent > {reply.strip()[:100]}")

        reply = agent.chat("Yes, please confirm it")
        print(f"  caller> Yes, please confirm it")
        print(f"  agent > {reply.strip()[:100]}")

        ok = True
        if agent.order.status != "confirmed":
            print("  FAIL: order not confirmed")
            ok = False
        items = {l.menu_id: l.quantity for l in agent.order.lines}
        if items != {"kottu-chicken": 4, "soda": 1}:
            print(f"  FAIL: wrong items {items} (expected 4 kottu + 1 soda)")
            ok = False
        else:
            print("  items correct: 4 x Chicken Kottu + 1 x soda")
        if agent.order.pickup_time != "18:30":
            print(f"  FAIL: pickup {agent.order.pickup_time!r}")
            ok = False
        if agent.order.total != 4 * 1450 + 180:
            print(f"  FAIL: total {agent.order.total} (expected {4 * 1450 + 180})")
            ok = False

        # what the DB says must match what the call agreed
        rows = store.recent_orders(limit=1)
        if not rows:
            print("  FAIL: nothing persisted to the DB")
            return False
        row = rows[0]
        db_items = {i["menu_id"]: i["quantity"] for i in row["items"]}
        if db_items == {"kottu-chicken": 4, "soda": 1} and row["pickup_time"] == "18:30":
            print(f"  DB row order #{row['id']} matches the call: OK")
        else:
            print(f"  FAIL: DB says {db_items} pickup {row['pickup_time']}")
            ok = False
        return ok


def main() -> None:
    offline_only = "--offline" in sys.argv
    all_ok = run_tests() and run_gates()
    if not offline_only:
        all_ok = run_live_conversation() and all_ok
    step("RESULT")
    print("ALL GREEN" if all_ok else "SOMETHING FAILED - see above")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
