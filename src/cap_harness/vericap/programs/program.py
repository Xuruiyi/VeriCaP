"""Compile a small declarative subset of CaP without evaluating model text."""

from __future__ import annotations

import ast
from dataclasses import dataclass
import re

# Role vocabulary, never benchmark identifiers or complete task strings.
NAMES = {
    "alphabet_soup": ("alphabet soup", "soup can", "can of soup"),
    "tomato_sauce": ("tomato sauce", "sauce can"),
    "bowl": ("bowl",),
    "basket": ("basket",),
    "plate": ("plate", "dish"),
    "top_drawer": ("top", "upper", "highest"),
    "bottom_drawer": ("bottom", "lowest", "lower"),
}

PROMPT = """Write a short Python call sequence for the instruction using only these calls.
place(item, receiver) for a single placement. Use one call per distinct object.
open_drawer(receiver) before insertion if requested. close_drawer(receiver) after insertion if requested.
Use string literals. Items: alphabet_soup, tomato_sauce, bowl. Receivers: basket, plate,
top_drawer, bottom_drawer. Opening and closing refer to the specific drawer.
Two basket placements form an unordered set unless an explicit order is requested.
The runtime checks accessibility, chooses grasps and landing sites, and can park an obstruction.
Return plain code only. When the instruction cannot be represented, use unsupported()."""


class InvalidProgram(ValueError):
    pass


@dataclass(frozen=True)
class Goal:
    items: tuple[str, ...]
    receiver: str
    open_first: bool = False
    close_after: bool = False
    ordered: bool = False

    def source(self):
        calls = []
        if self.open_first:
            calls.append(f'open_drawer("{self.receiver}")')
        calls.extend(f'place("{item}", "{self.receiver}")' for item in self.items)
        if self.close_after:
            calls.append(f'close_drawer("{self.receiver}")')
        return "\n".join(calls)


def roles(text):
    words = " " + re.sub(r"[^a-z0-9]+", " ", text.lower()) + " "
    hits = {}
    for role, aliases in NAMES.items():
        positions = [words.find(f" {a} ") for a in aliases if f" {a} " in words]
        if positions:
            hits[role] = min(positions)
    return sorted(hits, key=hits.get)


def literal_calls(code):
    if not isinstance(code, str) or not 0 < len(code) <= 1024:
        raise InvalidProgram("empty or overlong proposal")
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError) as exc:
        raise InvalidProgram("invalid syntax") from exc
    if not 1 <= len(tree.body) <= 4:
        raise InvalidProgram("expected one to four operations")
    for statement in tree.body:
        call = statement.value if isinstance(statement, ast.Expr) else None
        if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name) or call.keywords:
            raise InvalidProgram("only direct skill calls are allowed")
        if not all(isinstance(x, ast.Constant) and type(x.value) is str for x in call.args):
            raise InvalidProgram("only literal roles are allowed")
        yield (call.func.id, *(x.value for x in call.args))


def compile_goal(code, instruction):
    """Check ownership, sequence and explicit language obligations before moving."""
    ops = list(literal_calls(code))
    if ops == [("unsupported",)]:
        raise InvalidProgram("unsupported goal")
    opening = ops[0][0] == "open_drawer"
    closing = ops[-1][0] == "close_drawer"
    body = ops[int(opening) : len(ops) - int(closing)]
    if not body or any(len(op) != 3 or op[0] != "place" for op in body):
        raise InvalidProgram("invalid placement sequence")
    items = tuple(op[1] for op in body)
    dest = body[0][2]
    if any(op[-1] != dest for op in ops) or len(set(items)) != len(items):
        raise InvalidProgram("inconsistent receiver or repeated item")
    if (opening and len(ops[0]) != 2) or (closing and len(ops[-1]) != 2):
        raise InvalidProgram("invalid drawer operation")
    if dest == "basket":
        if not set(items) <= {"alphabet_soup", "tomato_sauce"}:
            raise InvalidProgram("unsupported package")
    elif dest not in ("plate", "top_drawer", "bottom_drawer") or items != ("bowl",):
        raise InvalidProgram("unsupported object or target")
    if (opening or closing) and not dest.endswith("_drawer"):
        raise InvalidProgram("a drawer operation needs a drawer")
    if (opening and dest != "top_drawer") or (closing and dest != "bottom_drawer"):
        raise InvalidProgram("unsupported articulation direction")
    tokens = set(re.findall(r"[a-z]+", instruction.lower()))
    if tokens.intersection({"not", "never", "except", "without", "instead"}):
        raise InvalidProgram("negative or exclusive instruction needs a different skill")
    anchors = roles(instruction)
    if not set(anchors) <= {*items, dest}:
        raise InvalidProgram("missing or conflicting named role")
    mentioned = set(anchors) & {"alphabet_soup", "tomato_sauce", "bowl"}
    if mentioned and mentioned != set(items):
        raise InvalidProgram("unrequested object")
    if "both" in tokens and len(items) != 2:
        raise InvalidProgram("incomplete set")
    if closing and not tokens.intersection({"close", "shut"}):
        raise InvalidProgram("unrequested closure")
    if tokens.intersection({"close", "shut"}) and not closing:
        raise InvalidProgram("closure omitted")
    if "open" in tokens and not opening:
        raise InvalidProgram("opening omitted")
    ordered = len(items) > 1 and bool(tokens.intersection({"then", "first", "before", "after"}))
    if ordered and ("after" in tokens or tuple(x for x in anchors if x in items) != items):
        raise InvalidProgram("unsupported or conflicting ordering")
    return Goal(items, dest, opening, closing, ordered)


def grammar(instruction):
    """Offline reference for this pilot vocabulary. It does not invoke a language model."""
    anchors = roles(instruction)
    items = tuple(x for x in anchors if x in ("alphabet_soup", "tomato_sauce", "bowl"))
    targets = [x for x in anchors if x not in items]
    words = set(re.findall(r"[a-z]+", instruction.lower()))
    if (
        len(targets) != 1
        or not items
        or not words.intersection({"put", "place", "move", "drop", "set"})
    ):
        raise InvalidProgram("ambiguous or unsupported request")
    return Goal(items, targets[0], "open" in words, bool({"shut", "close"} & words)).source()
