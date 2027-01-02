"""Link a separately admitted Environment appendix to an immutable first journal.

Only the independent evaluator supplies validated release records. The journal
does not grant approval, inspect unpublished assets, or start an episode.
"""

from contextlib import contextmanager
from copy import deepcopy
import json

from vericap_evaluation_plan import CONFIG
from vericap_formal_journal import FormalJournal, _freeze, _line
from vericap_formal_roster import (
    COMPLETE,
    FIRST,
    MIXED_COMPLETE,
    MIXED_FIRST,
    SCHEDULE,
    state_count,
)

from cap_harness.vericap.programs.expansion import content_id

N_FIRST = sum(FIRST.values())
N_COMPLETE = sum(COMPLETE.values())


def _required(identity):
    return type(identity) is str and bool(identity.strip())


def bind_environment(first, inventory, material):
    """Join 40 evaluated task/initial-state pairs to the reserved suffix, in order."""
    rows = inventory["rows"]
    mixed = inventory.get("schedule") == SCHEDULE
    n_first, n_complete = (sum(MIXED_FIRST.values()), sum(MIXED_COMPLETE.values())) if mixed else (N_FIRST, N_COMPLETE)
    if len(rows) != n_complete or len(first) != n_first or _line(rows[:n_first]) != _line(first):
        raise ValueError("changed first roster")
    suites = json.loads(CONFIG.read_bytes())["libero"]["suites"]
    expected = [f"Environment/{suite}/{t}" for suite in suites for t in range(10)]
    tasks = material["pairs"]
    if (len(expected) != 40 or len(set(expected)) != 40 or len(tasks) != 40
            or [p["task"] for p in tasks] != expected
            or material["source"] != "official" or not _required(material["release"])):
        raise ValueError("wrong Environment source or suite membership")
    suffix = []
    scopes = {row["task"] for row in first}
    for pair in tasks:
        if (any(not _required(pair[field]) for field in (
                "scope", "bddl_id", "language", "initial_file_id", "declaration_id", "verification_id"))
                or type(pair["saved"]) is not list or len(pair["saved"]) != (state_count(pair["task"]) if mixed else 5)):
            raise ValueError("missing task, declaration or saved-state evidence")
        scope = pair["scope"].split(":")
        if (len(scope) != 3 or scope[0] != "libero-pro" or not scope[1].isidentifier()
                or scope[2] != pair["task"].rsplit("/", 1)[-1] or pair["scope"] in scopes):
            raise ValueError("reused or ambiguous Environment scope")
        scopes.add(pair["scope"])
        seen = set()
        for index, saved in enumerate(pair["saved"]):
            if (type(saved["index"]) is not int or saved["index"] != index
                    or type(saved["seed"]) is not int or saved["seed"] != index + 1
                    or not _required(saved["state_id"]) or saved["state_id"] in seen):
                raise ValueError("invalid, duplicate or reordered saved state")
            seen.add(saved["state_id"])
            task = pair["task"]
            reserved = dict(panel="reliability", task=task, saved_index=index,
                            binding="official_pair_pending", slot=f"reliability/{task}/{index}")
            if _line(rows[n_first + len(suffix)]) != _line(reserved):
                raise ValueError("changed reserved Environment slot")
            suffix.append(dict(reserved, binding="verified_official_pair", seed=saved["seed"],
                               state_id=saved["state_id"], pair_id=content_id(pair), scope=pair["scope"],
                               bddl_id=pair["bddl_id"], language_id=content_id(pair["language"]),
                               declaration_id=pair["declaration_id"]))
    _freeze(first + suffix, material["release"], content_id(material))
    return suffix


class _Appendix(FormalJournal):
    """Its request set includes the first release, and its outcomes only the suffix."""

    def __init__(self, parent, rows, registration):
        self.path = parent.path.with_name(parent.path.name + ".environment")
        self.version = parent.version
        self.rows = deepcopy(rows)
        self.registration = registration
        self._file = None
        self._parent = parent
        self._reset()

    def _reset(self):
        super()._reset()
        self.requests.update(self._parent.requests)

    @contextmanager
    def locked(self, *, readonly=False):
        if self._parent._file is None or self._parent.prefix != self.registration["first"]:
            raise ValueError("reopen both linked journals before use")
        with super().locked(readonly=readonly):
            yield self

    def combined(self, *, held=None):
        if self._file is None or self._parent._file is None:
            raise ValueError("combined review requires both locked journals")
        return [*self._parent.done, *self.snapshot(held=held)]


@contextmanager
def environment_appendix(parent, inventory, *, version, registration, approval,
                         rebuild_first, verified_material, readonly=False):
    """Validate the immutable prefix and re-read evaluator attestations on each open.

    The release owner supplies the external registration and continuity decision
    identifiers. This operation has no credential or service side effects.
    """
    n_first = sum(MIXED_FIRST.values()) if inventory.get("schedule") == SCHEDULE else N_FIRST
    if (version != parent.version or len(parent.rows) != n_first
            or not _required(registration) or not _required(approval)
            or registration == parent.registration["registration"]):
        raise ValueError("missing separate registration or incompatible version")
    with parent.locked(readonly=True):
        if parent.open_slot is not None or len(parent.done) != n_first:
            raise ValueError("unsettled first registration")
        parent.verify_prefix(rebuild_first)
        material = verified_material()
        if (material["version"] != version or material["first_prefix"] != parent.prefix
                or material["continuity_id"] != approval or material["registration"] != registration):
            raise ValueError("wrong continuity evidence or frozen prefix")
        rows = bind_environment(parent.rows, inventory, material)
        link = dict(event="registered", stage="7-formal", panel="Environment",
                    registration=registration, version=version, first=parent.prefix,
                    continuity_id=approval, material_id=content_id(material),
                    order=content_id(rows), offset=n_first, count=len(rows))
        child = _Appendix(parent, rows, link)
        with child.locked(readonly=readonly):
            yield child
