"""Step 4a: the LLM-facing tools + execute_tool. The LLM is a guest, not an owner."""
import json
from typing import Callable

from .menu_search import MenuSearch, load_menu
from .order import Order

MENU = load_menu()  # id -> item dict, loaded once


# ---------------------------------------------------------------------------
# THE ONE TOOL REGISTRY. Two consumers, zero drift BY CONSTRUCTION:
#   - TOOLS_SPEC (below) -> text agent + eval (Mistral API JSON schema)
#   - voice_agent.make_tools -> LiveKit raw_schema built from the same dicts
# The registry owns every word the LLM reads about a tool, in both runtimes.
# ---------------------------------------------------------------------------
TOOL_REGISTRY: list[dict] = [
    {
        "name": "search_menu",
        "description": "Search the menu by what the caller said. Use when they "
                       "ask about items, prices, ingredients, or when a dish "
                       "name is unclear.",
        "parameters": {"type": "object", "required": ["query"], "properties": {
            "query": {"type": "string",
                      "description": "What the caller said/asked about."}}},
    },
    {
        "name": "add_item",
        "description": "Add a menu item to the order. Use only menu ids from "
                       "search_menu results or that the caller confirmed.",
        "parameters": {"type": "object", "required": ["menu_id"], "properties": {
            "menu_id": {"type": "string",
                        "description": "Menu item id, e.g. 'roll-fish'."},
            "quantity": {"type": "integer",
                         "description": "How many. Default 1, max 99."},
            "options": {"type": "array", "items": {"type": "string"},
                        "description": "Modifiers like 'extra hot', 'coke'."}}},
    },
    {
        "name": "update_item",
        "description": "Change the quantity or add options on an existing "
                       "order line ('make it four').",
        "parameters": {"type": "object", "required": ["line_id"], "properties": {
            "line_id": {"type": "integer",
                        "description": "The line number in the order."},
            "quantity": {"type": "integer",
                         "description": "New quantity (1-99), or omit."},
            "add_options": {"type": "array", "items": {"type": "string"},
                            "description": "Extra options to add to the line."}}},
    },
    {
        "name": "remove_item",
        "description": "Remove an order line entirely.",
        "parameters": {"type": "object", "required": ["line_id"], "properties": {
            "line_id": {"type": "integer",
                        "description": "The line number to remove."}}},
    },
    {
        "name": "replace_item",
        "description": "Swap an existing order line for a DIFFERENT dish "
                       "(menu_id changes): 'change the sandwiches to deviled "
                       "chicken'. Same-dish edits use update_item. Old dish's "
                       "options are discarded unless you set new ones.",
        "parameters": {"type": "object",
                       "required": ["line_id", "new_menu_id"], "properties": {
            "line_id": {"type": "integer",
                        "description": "The line number to change."},
            "new_menu_id": {"type": "string",
                            "description": "Menu id of the replacement dish."},
            "quantity": {"type": "integer",
                         "description": "New quantity, or omit to keep."},
            "options": {"type": "array", "items": {"type": "string"},
                        "description": "Options for the new dish."}}},
    },
    {
        "name": "filter_menu",
        "description": "Filter the WHOLE menu by exact fields. Use for "
                       "questions like 'anything without onions?', 'what is "
                       "vegetarian?', 'nothing spicy'. Not for similarity "
                       "searches.",
        "parameters": {"type": "object", "properties": {
            "no_onions": {"type": "boolean",
                          "description": "Only items without onions."},
            "veg_only": {"type": "boolean",
                          "description": "Only vegetarian items."},
            "max_spicy": {"type": "integer",
                          "description": "Only items with spicy <= this (0-3)."}}},
    },
    {
        "name": "read_order",
        "description": "Read the current order state: every line with its "
                       "line number, quantity, options and total. ALWAYS call "
                       "before reading the order back to the caller, and "
                       "always speak the numbers THIS tool returns.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "name": "set_pickup_time",
        "description": "Set when the caller will pick up. Normalize what they "
                       "said into clock time, e.g. '6:30 PM' or '18:30'. A bare "
                       "hour like '7' is ambiguous - ask AM or PM first.",
        "parameters": {"type": "object", "required": ["time"], "properties": {
            "time": {"type": "string",
                     "description": "Normalized clock time like '6:30 PM'."}}},
    },
    {
        "name": "note_frustration",
        "description": "Call ONCE when you detect the caller struggling "
                       "('what?', 'repeat', asks to slow down, corrects you "
                       "twice in a row). Give a short reason.",
        "parameters": {"type": "object", "required": ["reason"], "properties": {
            "reason": {"type": "string",
                       "description": "Short reason, e.g. 'unclear pickup time'."}}},
    },
    {
        "name": "confirm_order",
        "description": "Lock the order - no changes after this. Requires "
                       "items, a pickup time, AND a read_order after the last "
                       "change (if the last read is stale, this returns an "
                       "error: call read_order first). Only call after the "
                       "caller agreed to the read-back.",
        "parameters": {"type": "object", "properties": {}},
    },
]

TOOLS_SPEC = [{"type": "function",
               "function": {"name": r["name"],
                            "description": r["description"],
                            "parameters": r["parameters"]}}
              for r in TOOL_REGISTRY]

MUTATING_TOOLS = {"add_item", "update_item", "remove_item", "replace_item",
                  "set_pickup_time"}


class ToolBox:
    """Wires the tools to one Order + one MenuSearch. Owns execute_tool."""

    def __init__(self, order: Order, searcher: MenuSearch,
                 store=None) -> None:
        self.order = order
        self.searcher = searcher
        self.store = store   # optional OrderStore: confirmed orders get persisted
        self.frustration_events: list[str] = []   # evidence for evaluation (step 12)
        self.slow_mode = False          # set by note_frustration: code-owned state
        self._last_read_state = None    # snapshot at the last read_order call
        self.handlers: dict[str, Callable[[dict], str]] = {
            "search_menu": self._search_menu,
            "add_item": self._add_item,
            "update_item": self._update_item,
            "remove_item": self._remove_item,
            "replace_item": self._replace_item,
            "filter_menu": self._filter_menu,
            "read_order": self._read_order,
            "set_pickup_time": self._set_pickup_time,
            "note_frustration": self._note_frustration,
            "confirm_order": self._confirm_order,
        }

    def execute(self, name: str, args: dict) -> str:
        """Run one tool call. ALWAYS returns text: errors become messages for the LLM.
        Catches EVERYTHING: an escaping exception kills the conversation, and
        LLMs send string numbers / missing keys often enough to matter."""
        tool = self.handlers.get(name)
        if tool is None:
            return f"Unknown tool: {name}"
        if not isinstance(args, dict):
            return "ERROR: tool arguments must be an object."
        try:
            result = tool(args)
        except KeyError as e:
            return (f"ERROR: missing argument {e}. Ask the caller if unclear, "
                    f"or call the tool again with the required fields.")
        except (ValueError, TypeError, RuntimeError) as e:
            # business rules and bad values: the message itself is useful
            return f"ERROR: {e}"
        except Exception as e:   # noqa: BLE001 - a tool must never crash a call
            return (f"ERROR: internal failure in {name} ({type(e).__name__}). "
                    f"Tell the caller to hold and try again.")
        # CODE GATES (formerly prompt hopes):
        if name in MUTATING_TOOLS:
            self._last_read_state = None     # any change makes reads stale
        elif name == "read_order":
            self._last_read_state = self._order_state()
        return result

    def _order_state(self):
        """Comparable snapshot of everything a read-back must reflect."""
        return ([(l.line_id, l.menu_id, l.quantity, tuple(l.options),
                  l.unit_price) for l in self.order.lines],
                self.order.pickup_time, self.order.total)

    @staticmethod
    def _as_int(value, field: str) -> int:
        """LLMs send numbers as strings ('2' not 2). Coerce, then validate."""
        if isinstance(value, str):
            value = value.strip()
        try:
            return int(value)
        except (TypeError, ValueError):
            raise TypeError(f"{field} must be a whole number, got {value!r}")

    def _search_menu(self, args: dict) -> str:
        results = self.searcher.search(args["query"], k=3)
        if not results:
            return "No menu matches found. Ask the caller to describe the dish."
        return json.dumps(
            [{"id": item["id"], "name": item["name"], "price": item["price"],
              "spicy": item["spicy"], "contains_onions": item["contains_onions"],
              "options": item["options"], "score": round(score, 2)}
             for item, score in results],
            ensure_ascii=False)

    def _add_item(self, args: dict) -> str:
        menu_id = args["menu_id"]
        item = MENU.get(menu_id)
        if item is None:
            return (f"ERROR: unknown menu id '{menu_id}'. "
                    f"Call search_menu first and use one of the returned ids.")
        # Validation: the menu owns the list of legal options, not the LLM.
        requested = args.get("options") or []
        allowed = item.get("options", [])
        unknown = [o for o in requested if o not in allowed]
        if unknown:
            return (f"ERROR: '{', '.join(unknown)}' is not an option for "
                    f"{item['name']}. Allowed options: {allowed or 'none'}.")
        line = self.order.add_item(
            menu_id, item["name"], item["unit"] if "unit" in item else item["price"],
            quantity=self._as_int(args.get("quantity", 1), "quantity"),
            options=requested,
        )
        return f"Added line {line.line_id}: {line.quantity} x {line.name}. Current total: {self.order.total} LKR"

    def _update_item(self, args: dict) -> str:
        # Options are menu facts: validate add_options exactly like add_item.
        # (The LLM must not attach 'pineapple' to a kottu by imagination.)
        if args.get("add_options"):
            line = self.order.find_line(self._as_int(args["line_id"], "line_id"))
            item = MENU.get(line.menu_id, {})
            allowed = item.get("options", [])
            unknown = [o for o in args["add_options"] if o not in allowed]
            if unknown:
                return (f"ERROR: '{', '.join(unknown)}' is not an option for "
                        f"{item.get('name', line.name)}. "
                        f"Allowed options: {allowed or 'none'}.")
        line = self.order.update_item(
            self._as_int(args["line_id"], "line_id"),
            quantity=(self._as_int(args["quantity"], "quantity")
                      if args.get("quantity") is not None else None),
            add_options=args.get("add_options"))
        return f"Updated line {line.line_id}: {line.quantity} x {line.name}" \
               + (f" ({', '.join(line.options)})" if line.options else "") \
               + f". Current total: {self.order.total} LKR"

    def _remove_item(self, args: dict) -> str:
        line_id = self._as_int(args["line_id"], "line_id")
        self.order.remove_item(line_id)
        return f"Removed line {line_id}. Current total: {self.order.total} LKR"

    def _filter_menu(self, args: dict) -> str:
        """Whole-catalog exact filter. No embeddings, no API, always complete."""
        items = list(MENU.values())
        if args.get("no_onions"):
            items = [i for i in items if not i["contains_onions"]]
        if args.get("veg_only"):
            items = [i for i in items if i["veg"]]
        if args.get("max_spicy") is not None:
            max_spicy = self._as_int(args["max_spicy"], "max_spicy")
            items = [i for i in items if i["spicy"] <= max_spicy]
        if not items:
            return "No items match that filter."
        return json.dumps(
            [{"id": i["id"], "name": i["name"], "price": i["price"], "spicy": i["spicy"]}
             for i in items],
            ensure_ascii=False)

    def _replace_item(self, args: dict) -> str:
        line_id = self._as_int(args["line_id"], "line_id")
        new_id = args["new_menu_id"]
        item = MENU.get(new_id)
        if item is None:
            return (f"ERROR: unknown menu id '{new_id}'. "
                    f"Call search_menu first and use one of the returned ids.")
        requested = args.get("options")
        if requested is not None:          # validate exactly like add_item
            allowed = item.get("options", [])
            unknown = [o for o in requested if o not in allowed]
            if unknown:
                return (f"ERROR: '{', '.join(unknown)}' is not an option for "
                        f"{item['name']}. Allowed options: {allowed or 'none'}.")
        line = self.order.replace_item(
            line_id, new_id, item["name"],
            item["unit"] if "unit" in item else item["price"],
            quantity=(self._as_int(args["quantity"], "quantity")
                      if args.get("quantity") is not None else None),
            options=requested)   # None DISCARDS the old dish's options (by design)
        return (f"Replaced line {line.line_id}: now {self._describe_line(line)}")

    def _describe_line(self, line) -> str:
        options = f" ({', '.join(line.options)})" if line.options else ""
        return f"{line.quantity} x {line.name}{options}. Total: {self.order.total} LKR"

    def _read_order(self, args: dict) -> str:
        """Ground truth for read-backs. Kills 'agent misreported the order' bugs."""
        return self.order.summary().replace("\n", " | ")

    @staticmethod
    def _normalize_time(raw: str) -> str | None:
        """'6:30 pm'/'18:30'/'6.30 pm' -> 'HH:MM' 24h. None if unparseable
        OR ambiguous: a bare hour 1-11 with no AM/PM is a guess, and rule 5
        says never guess morning vs evening - return None and let the agent ask."""
        import re
        text = raw.strip().lower()
        text = re.sub(r"(\d)\.(\d)", r"\1:\2", text)   # '6.30 pm' (Voxtral style)
        match = re.fullmatch(r"\s*(\d{1,2})(?::(\d{2}))?\s*(am|pm)?\s*", text)
        if not match:
            return None
        hour = int(match.group(1))
        minute = int(match.group(2) or 0)
        meridiem = match.group(3)
        if meridiem and hour > 12:        # '13 pm' is not a time
            return None
        if not match.group(2) and meridiem is None and 1 <= hour <= 12:
            return None                  # bare hour: AM or PM is a guess
        if meridiem == "pm" and hour < 12:
            hour += 12
        if meridiem == "am" and hour == 12:
            hour = 0
        if not (0 <= hour <= 23 and 0 <= minute <= 59):
            return None
        return f"{hour:02d}:{minute:02d}"

    def _set_pickup_time(self, args: dict) -> str:
        normalized = self._normalize_time(args["time"])
        if normalized is None:
            return (f"ERROR: could not read '{args['time']}' as a time. "
                    f"Ask the caller again, e.g. 'six thirty PM'.")
        self.order.pickup_time = normalized
        return f"Pickup time set to {normalized}."

    def _note_frustration(self, args: dict) -> str:
        """Evidence only: counts struggles so evaluation can measure them.
        Never changes order state; the MODE change is the LLM's job (prompt rule 13)."""
        self.frustration_events.append(args.get("reason", "unspecified"))
        self.slow_mode = True            # mode is CURRENT STATE, not memory
        return ("Acknowledged. Continue in slow mode: short sentences, "
                "one item and one question at a time.")

    def _confirm_order(self, args: dict) -> str:
        # GATE 1 (rule 5, enforced in code): confirm needs a read_order that
        # reflects the CURRENT order. If anything changed since the last read,
        # the model must read again - no confirming from memory, ever.
        if self._last_read_state != self._order_state():
            raise ValueError("the order changed since the last read_order "
                             "(or was never read): call read_order first, "
                             "read it to the caller, then confirm")
        # GATE 2 + ATOMIC persistence (review bug 1): if the save fails, the
        # lock is REVERTED. A caller told 'confirmed' must have a DB row.
        from datetime import datetime
        if self.store is not None:
            try:
                self.order.confirm_order()          # locks (checks empty/pickup)
            except (ValueError, RuntimeError):
                raise                                # business rules: pass through
            try:
                order_id = self.store.save_order(
                    self.order,
                    confirmed_at=datetime.now().isoformat(timespec="seconds"))
            except Exception as e:                   # noqa: BLE001
                self.order.status = "open"           # revert: order can retry
                raise RuntimeError(
                    f"could not save the order, nothing was confirmed "
                    f"({type(e).__name__}); try confirm_order again")
            return f"ORDER #{order_id} CONFIRMED:\n" + self.order.summary()
        return "CONFIRMED:\n" + self.order.confirm_order()
