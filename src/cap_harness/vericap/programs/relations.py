"""Public episode state. Persistent identities do not own the latest pose."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import re

from .capabilities import libero_panda_capability, resolve_bot_capability
from .program import InvalidProgram, literal_calls, roles

LIBERO_ARM = libero_panda_capability().arm_spec


@dataclass(frozen=True)
class Relation:
    verb: str
    subject: str
    target: str
    lifetime: str = "final"

    @property
    def key(self):
        return f"{self.verb}({self.subject},{self.target})"


@dataclass(frozen=True)
class Reading:
    part: str
    xyz_m: tuple[float, ...]
    step: int
    tolerance_m: float
    frame: str = "base"
    camera: str = "agentview"


@dataclass(frozen=True)
class Fact:
    value: bool | None
    dependencies: tuple[str, ...]
    step: int


@dataclass
class SceneState:
    bindings: dict[str, Reading] = field(default_factory=dict)
    latest: dict[str, Reading] = field(default_factory=dict)
    facts: dict[str, Fact] = field(default_factory=dict)

    def measure(self, role, reading):
        self.bindings.setdefault(role, reading)
        self.latest[role] = reading

    def invalidate(self, *changed):
        affected = set(changed)
        for role in changed:
            self.latest.pop(role, None)
        while True:
            new = {
                key for key, fact in self.facts.items() if affected.intersection(fact.dependencies)
            } - affected
            if not new:
                break
            affected.update(new)
        for key in affected.intersection(self.facts):
            self.facts[key] = replace(self.facts[key], value=None)

    def holds(self, relation):
        fact = self.facts.get(relation.key)
        return fact is not None and fact.value is True


@dataclass(frozen=True)
class Plan:
    goals: tuple[Relation, ...]
    ordered: bool
    clearance_m: float = 0.0
    protect: tuple[str, ...] = ("established placements", "uninvolved objects")

    def pending(self, state):
        return [g for g in self.goals if not state.holds(g)]


def public_request(instruction, bot, turn, completed, reason, prompt, *, capability=None):
    cap = capability or resolve_bot_capability(bot)
    arm_dict = asdict(cap.arm_spec)
    return dict(
        instruction=instruction,
        remaining=bot.limit - bot.steps,
        turn=turn,
        completed=dict(completed),
        reason=reason,
        prompt=prompt,
        arm=arm_dict,
        time_s=bot.steps * cap.period_s,
    )


PROMPT = """Write only literal calls. place(item, receiver) once per requested item.
Use open_drawer(receiver) for requested opening, close_drawer(receiver) or close_door(receiver)
for requested closure. Use push("plate","stove_front") or turn_on("stove") for contact.
Items: alphabet_soup, tomato_sauce, bowl, book, mug. Receivers: basket, top_drawer,
bottom_drawer, plate, back_compartment, microwave. Preserve order if specified.
Optional clearance("base","N") adds N millimetres (0 to 5) to swept drawer clearance.
No imports, expressions, or other actions."""

RECEIVERS = {"basket", "plate", "top_drawer", "bottom_drawer", "back_compartment", "microwave"}


def reference(instruction):
    """Legacy switchable Stage 1-4 rule baseline (retained for recount compatibility)."""
    text = " ".join(re.findall("[a-z]+", instruction.lower()))
    words = set(text.split())
    if words & {"not", "never", "except", "without", "instead", "after", "only", "neither"}:
        raise InvalidProgram("unsupported scope or order")
    if " then " in text:
        left, right = text.split(" then ", 1)
        if any(x in left.split() for x in RECEIVERS) and set(right.split()) & {
            "place",
            "put",
            "move",
        }:
            return reference(left) + "\n" + reference(right)
    if ("push" in words or "turn" in words) and (
        set(roles(text)) - {"plate"}
        or words & {"book", "mug", "microwave", "close", "open"}
        or {"turn", "push"} <= words
        or ("turn" in words and "plate" in words)
    ):
        raise InvalidProgram("unsupported combined contact goal")
    if "push" in words and {"plate", "front", "stove"} <= words:
        return 'push("plate","stove_front")'
    if {"turn", "on", "stove"} <= words:
        return 'turn_on("stove")'
    anchors = roles(text)
    for label, alias in (
        ("book", "book"),
        ("back_compartment", "back compartment"),
        ("mug", "mug"),
        ("microwave", "microwave"),
    ):
        if alias in text:
            anchors.append(label)
    dest = [a for a in anchors if a in RECEIVERS]
    items = [a for a in anchors if a not in dest]
    if (
        len(dest) != 1
        or not items
        or not words & {"put", "place", "set", "move", "drop"}
        or (words & {"both", "two"} and len(items) != 2)
    ):
        raise InvalidProgram("ambiguous roles")
    target = dest[0]
    supported = {
        "basket": {"alphabet_soup", "tomato_sauce"},
        "plate": {"bowl"},
        "top_drawer": {"bowl"},
        "bottom_drawer": {"bowl"},
        "back_compartment": {"book"},
        "microwave": {"mug"},
    }
    if not set(items) <= supported[target] or ({"close", "shut"} & words and "open" in words):
        raise InvalidProgram("unsupported part or conflicting access requirement")
    ops = []
    if "open" in words:
        if not target.endswith("_drawer"):
            raise InvalidProgram("opening requires a drawer")
        ops.append(f'open_drawer("{target}")')
    ops.extend(f'place("{a}","{target}")' for a in items)
    if words & {"close", "shut"}:
        if not target.endswith("_drawer") and target != "microwave":
            raise InvalidProgram("cannot close this receiver")
        op = "close_door" if target == "microwave" else "close_drawer"
        ops.append(f'{op}("{target}")')
    return "\n".join(ops)


def compile_plan(source, instruction):
    expected = list(literal_calls(reference(instruction)))
    calls = list(literal_calls(source))
    extra = 0.0
    if calls[0][0] == "clearance":
        op = calls.pop(0)
        if (
            len(op) != 3
            or op[1] != "base"
            or op[2] not in tuple("012345")
            or not any(x[0] == "open_drawer" for x in expected)
        ):
            raise InvalidProgram("invalid frame, clearance or skill")
        extra = int(op[2]) / 1000.0
    ordered = bool(set(re.findall("[a-z]+", instruction.lower())) & {"then", "first", "before"})
    if calls != expected and (
        ordered or any(x[0] != "place" for x in expected) or sorted(calls) != sorted(expected)
    ):
        raise InvalidProgram("wrong roles, missing goal or invalid order")
    goals = []
    for verb, *args in calls:
        if verb == "place":
            goals.append(Relation(verb, *args))
        elif verb == "push":
            goals.append(Relation("push", *args))
        elif verb == "turn_on":
            goals.append(Relation("rotate", args[0], "on"))
        elif verb == "open_drawer":
            goals.append(Relation("open", args[0], "access", "maintain"))
        else:
            goals.append(Relation("close", args[0], "shut"))
    if len(set(goals)) != len(goals):
        raise InvalidProgram("duplicate role")
    return Plan(tuple(goals), ordered, clearance_m=extra)
