"""Public episode state. Persistent identities do not own the latest pose."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import math
import re
from typing import Any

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
    source: str = "rgb_d"
    error_m: float | None = None
    error_rad: float | None = None
    version: int = 0
    valid: bool = True
    instance_id: str | None = None
    stale_reason: str | None = None


@dataclass(frozen=True)
class Fact:
    value: bool | None
    dependencies: tuple[str, ...]
    step: int
    status: str = ""
    evidence_versions: dict[str, int] = field(default_factory=dict)
    evidence_source: str = ""
    invalidation_reason: str | None = None

    def __post_init__(self) -> None:
        if not self.status:
            derived = "true" if self.value is True else ("false" if self.value is False else "unknown")
            object.__setattr__(self, "status", derived)


@dataclass
class ObjectState:
    """Stable instance-level record separating write-once baselines from mutable readings."""

    instance_id: str
    role: str
    initial_baseline: Reading | None = None
    readings: dict[str, Reading] = field(default_factory=dict)
    version: int = 0
    visibility: str = "visible"  # visible, occluded, unknown
    stale: bool = False
    protected: bool = False
    last_step: int = -1


def _base_role(label: str) -> str:
    return label.split("[", 1)[0].split("@", 1)[0]


@dataclass
class SceneState:
    bindings: dict[str, Reading] = field(default_factory=dict)
    latest: dict[str, Reading] = field(default_factory=dict)
    facts: dict[str, Fact] = field(default_factory=dict)
    objects: dict[str, ObjectState] = field(default_factory=dict)
    skipped: dict[str, Fact] = field(default_factory=dict)
    history_losses: list[dict[str, Any]] = field(default_factory=list)
    observation_gaps: list[dict[str, Any]] = field(default_factory=list)
    _next_version: int = 1

    def _ensure_object(self, role: str, *, instance_id: str | None = None) -> ObjectState:
        obj = self.objects.get(role)
        if obj is not None and instance_id is not None and obj.instance_id != instance_id:
            raise ValueError(f"instance identity mismatch for {role}")
        if obj is None:
            obj = ObjectState(instance_id=instance_id or role, role=role)
            self.objects[role] = obj
        return obj

    def _reading_owner(self, role, reading, instance_id):
        if (not reading.valid or reading.stale_reason or not reading.xyz_m
                or not all(math.isfinite(v) for v in (*reading.xyz_m, reading.tolerance_m))
                or reading.tolerance_m < 0 or reading.step < 0):
            raise ValueError(f"invalid reading for {role}")
        if instance_id and reading.instance_id and instance_id != reading.instance_id:
            raise ValueError(f"instance identity mismatch for {role}")
        return self._ensure_object(role, instance_id=instance_id or reading.instance_id)

    def set_baseline(
        self,
        role: str,
        reading: Reading,
        *,
        instance_id: str | None = None,
        protected: bool = False,
    ) -> Reading:
        """Write-once initial baseline. Refuses silent overwriting after motion or recovery."""
        obj = self._reading_owner(role, reading, instance_id)
        if obj.initial_baseline is not None:
            if tuple(obj.initial_baseline.xyz_m) != tuple(reading.xyz_m):
                raise ValueError(f"cannot overwrite immutable baseline for {role}")
            if protected:
                obj.protected = True
            return obj.initial_baseline
        stamped = replace(
            reading,
            version=self._next_version,
            instance_id=obj.instance_id,
            valid=True,
            stale_reason=None,
        )
        self._next_version += 1
        obj.last_step = max(obj.last_step, reading.step)
        obj.initial_baseline = stamped
        obj.protected = obj.protected or protected
        obj.version = max(obj.version, stamped.version)
        self.bindings.setdefault(role, stamped)
        return stamped

    def measure(self, role: str, reading: Reading, *, instance_id: str | None = None) -> Reading:
        obj = self._reading_owner(role, reading, instance_id)
        if reading.step < obj.last_step:
            raise ValueError(f"out of order measurement for {role}")
        obj.last_step = reading.step
        ver = self._next_version
        self._next_version += 1
        stamped = replace(
            reading,
            version=ver,
            instance_id=obj.instance_id,
            valid=True,
            stale_reason=None,
        )
        obj.readings[reading.part] = stamped
        obj.version = ver
        obj.visibility = "visible"
        obj.stale = False
        self.bindings.setdefault(role, reading)
        self.latest[role] = stamped
        return stamped

    def mark_visibility(
        self,
        role: str,
        visibility: str,
        *,
        step: int | None = None,
        reason: str = "",
    ) -> None:
        if visibility not in ("visible", "occluded", "unknown"):
            raise ValueError(f"invalid visibility state: {visibility!r}")
        obj = self._ensure_object(role)
        if step is not None and step < obj.last_step:
            raise ValueError(f"out of order visibility for {role}")
        if step is not None:
            obj.last_step = step
        obj.visibility = visibility
        if visibility != "visible":
            obj.stale = True
            obj.readings = {k: replace(r, valid=False, stale_reason=reason or visibility)
                            for k, r in obj.readings.items()}
            self.latest.pop(role, None)
            self.observation_gaps.append(
                {
                    "role": role,
                    "instance_id": obj.instance_id,
                    "visibility": visibility,
                    "step": step,
                    "reason": reason or f"visibility:{visibility}",
                }
            )

    def is_fresh(
        self,
        role: str,
        *,
        current_step: int | None = None,
        max_age_steps: int | None = None,
        min_version: int | None = None,
    ) -> bool:
        obj = self.objects.get(role)
        latest = self.latest.get(role)
        if latest is None or not latest.valid:
            return False
        if obj is not None and (obj.stale or obj.visibility != "visible"):
            return False
        if min_version is not None and latest.version < min_version:
            return False
        if current_step is not None and current_step < latest.step:
            return False
        if current_step is not None and max_age_steps is not None:
            if current_step - latest.step > max_age_steps:
                return False
        return True

    def record_fact(
        self,
        key: str,
        value: bool | None,
        dependencies: tuple[str, ...],
        step: int,
        *,
        source: str = "",
        status: str | None = None,
        invalidation_reason: str | None = None,
    ) -> Fact:
        versions = {
            dep: self.objects[dep].version
            for dep in dependencies
            if dep in self.objects
        }
        fact = Fact(
            value=value,
            dependencies=tuple(dependencies),
            step=step,
            status=status or "",
            evidence_versions=versions,
            evidence_source=source,
            invalidation_reason=invalidation_reason,
        )
        self.skipped.pop(key, None)
        self.facts[key] = fact
        return fact

    def record_skipped(
        self,
        key: str,
        dependencies: tuple[str, ...],
        step: int,
        *,
        reason: str = "condition_untriggered",
    ) -> Fact:
        """Record an untriggered conditional goal WITHOUT creating a completed/true fact."""
        fact = Fact(
            value=None,
            dependencies=tuple(dependencies),
            step=step,
            status="skipped",
            invalidation_reason=reason,
        )
        self.skipped[key] = fact
        # Ensure it never masquerades as True in self.facts.
        existing = self.facts.get(key)
        if existing is None or existing.value is True:
            self.facts[key] = fact
        return fact

    def record_loss(
        self,
        role: str,
        step: int,
        *,
        reason: str = "",
        displacement_m: float | None = None,
        baseline: tuple[float, ...] | list[float] | None = None,
        observed: tuple[float, ...] | list[float] | None = None,
    ) -> dict[str, Any]:
        """Append-only historical protection breach. Returning to origin NEVER clears it."""
        obj = self._ensure_object(role)
        entry = {
            "role": role,
            "instance_id": obj.instance_id,
            "step": step,
            "reason": reason,
            "displacement_m": displacement_m,
            "baseline": None if baseline is None else [float(v) for v in baseline],
            "observed": None if observed is None else [float(v) for v in observed],
        }
        self.history_losses.append(entry)
        return entry

    def record_gap(self, role: str, step: int, *, reason: str = "") -> dict[str, Any]:
        obj = self._ensure_object(role)
        entry = {
            "role": role,
            "instance_id": obj.instance_id,
            "step": step,
            "reason": reason,
        }
        self.observation_gaps.append(entry)
        return entry

    def has_loss(self, role: str | None = None) -> bool:
        if role is None:
            return bool(self.history_losses)
        return any(entry["role"] == role for entry in self.history_losses)

    def invalidate(
        self,
        *changed: str,
        reason: str = "state_changed",
        preserve_keys: set[str] | frozenset[str] = frozenset(),
    ) -> list[str]:
        """Revoke latest readings and dependent facts while preserving baselines and losses."""
        affected = set(changed)
        affected_bases = {_base_role(r) for r in changed}
        for role in list(self.latest):
            if role in affected or _base_role(role) in affected_bases:
                self.latest.pop(role, None)
        for role, obj in self.objects.items():
            if role in affected or _base_role(role) in affected_bases:
                obj.stale = True
                obj.readings = {
                    part: replace(rd, valid=False, stale_reason=reason)
                    for part, rd in obj.readings.items()
                }
        while True:
            new = {
                key
                for key, fact in self.facts.items()
                if key not in preserve_keys
                and any(
                    d in affected or _base_role(d) in affected_bases
                    for d in fact.dependencies
                )
            } - affected
            if not new:
                break
            affected.update(new)
        revoked: list[str] = []
        for key in affected.intersection(self.facts):
            if key in preserve_keys:
                continue
            prev = self.facts[key]
            if prev.status == "skipped":
                continue
            self.facts[key] = replace(
                prev,
                value=None,
                status="unknown",
                invalidation_reason=reason,
            )
            revoked.append(key)
        return revoked

    def holds(self, relation) -> bool:
        key = relation.key if hasattr(relation, "key") else str(relation)
        fact = self.facts.get(key)
        if fact is None or fact.value is not True or fact.status != "true":
            return False
        for dep, expected_ver in fact.evidence_versions.items():
            obj = self.objects.get(dep)
            if obj is not None and (obj.stale or obj.version != expected_ver):
                return False
        return True

    def summary(self) -> dict[str, Any]:
        return {
            "instances": len(self.objects),
            "fresh_roles": sorted(r for r in self.latest if self.is_fresh(r)),
            "stale_roles": sorted(r for r, o in self.objects.items() if o.stale),
            "facts_true": sorted(k for k in self.facts if self.holds(k)),
            "facts_unknown": sorted(k for k, f in self.facts.items() if f.status == "unknown"),
            "skipped": sorted(self.skipped),
            "history_losses": list(self.history_losses),
            "observation_gaps": len(self.observation_gaps),
        }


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
