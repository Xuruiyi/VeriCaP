"""Register and run 96 natural layouts under the Stage 3 contact protocol."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from cap_harness.artifacts import atomic_json
from cap_harness.vericap.release import read_json
from vericap_stage2a_patch import bind_version
from vericap_stage2b import Case, rollout


@dataclass(frozen=True)
class Family:
    task: int
    lineage: str
    target: tuple[str, str]
    receiver: tuple[str, str]
    relation: str
    contacts: tuple[str, str]
    protected: tuple[str, str] | None = None
    handle: tuple[str, str] | None = None
    suite: str = "libero_90"

    @property
    def case(self):
        return Case(self.lineage, "libero-pro", self.suite, self.task, ("natural", "natural"), 1600)


PANEL = (
    Family(2, "kitchen10-bowl-open-drawer", ("black bowl", "akita_black_bowl_1"),
           ("interior of open top wooden drawer", "site:wooden_cabinet_1_top_region"), "in", ("rim", "side")),
    Family(9, "kitchen1-bowl-on-plate", ("black bowl", "akita_black_bowl_1"),
           ("white plate", "plate_1"), "on", ("rim", "side")),
    Family(16, "kitchen2-bowl-stack", ("front black bowl", "akita_black_bowl_1"),
           ("middle black bowl", "akita_black_bowl_2"), "on", ("rim", "side"),
           ("middle black bowl", "akita_black_bowl_2")),
    Family(32, "kitchen5-ketchup-open-drawer", ("ketchup bottle", "ketchup_1"),
           ("interior of open white top drawer", "site:white_cabinet_1_top_region"), "in", ("top", "side")),
    Family(37, "kitchen7-bowl-adjacent-plate", ("white bowl", "white_bowl_1"),
           ("white plate", "plate_1"), "right_of", ("rim", "side")),
    Family(42, "kitchen9-pan-under-shelf", ("frying pan", "chefmate_8_frypan_1"),
           ("bottom opening of wooden shelf", "site:wooden_two_layer_shelf_1_bottom_region"), "under",
           ("handle", "rim"), handle=("frying pan handle", "geom:chefmate_8_frypan_1_g5")),
    Family(55, "living3-can-in-tray", ("alphabet soup can", "alphabet_soup_1"),
           ("wooden tray", "wooden_tray_1"), "in", ("top", "side")),
    Family(62, "living4-bottle-in-tray", ("salad dressing bottle", "new_salad_dressing_1"),
           ("wooden tray", "wooden_tray_1"), "in", ("top", "side")),
    Family(77, "study2-book-back-caddy", ("black book", "black_book_1"),
           ("back compartment of desk caddy", "site:desk_caddy_1_back_contain_region"), "in", ("edge", "top")),
    Family(84, "study3-mug-adjacent-caddy", ("red mug", "red_coffee_mug_1"),
           ("desk caddy", "desk_caddy_1"), "right_of", ("rim", "side")),
    Family(88, "study4-book-shelf", ("right yellow book", "yellow_book_1"),
           ("wooden cabinet bookshelf opening", "site:wooden_two_layer_shelf_1_top_region"), "shelf", ("edge", "top")),
    Family(6, "goal-cream-cheese-into-bowl", ("cream cheese box", "cream_cheese_1"),
           ("black bowl", "akita_black_bowl_1"), "in", ("top", "side"), suite="libero_goal"),
)
SEEDS = tuple(range(401, 409))
ARMS = {"A": SEEDS, "C": SEEDS, "B": SEEDS[:4], "BC": SEEDS[:4], "D": SEEDS[5:], "alternate": SEEDS[:5]}


def family_inputs(family, diagnostic):
    target, receiver = family.target[0], family.receiver[0]
    bindings = dict(pair for pair in (family.target, family.receiver, family.protected, family.handle) if pair)
    protected = (family.protected[0],) if family.protected else ()
    handle = family.handle[0] if family.handle else None
    source = (f"result = vericap_transfer({target!r}, {receiver!r}, {family.relation!r}, "
              f"contacts={family.contacts!r}, handle={handle!r}, preserve={protected!r})\n")
    return source, {"scope": family.case.scope, "bindings": bindings, "diagnostic": diagnostic,
                    "required": {"released": [target], "preserve_position": list(protected)}}


def execute(root, case, arm, seeds, source, audit, workers, commit):
    audit_path = (root / "audit-inputs" / f"{case.name}.json").resolve()
    manifest = {"version": "stage3-contact-development", "execution_profile": "stage3", "contact_arm": arm,
                "contact_audit_file": str(audit_path)}
    paths = rollout(root / "runs", case, "natural", arm, manifest, seeds, workers, commit, source=source)
    return {"lineage": case.name, "arm": arm, "seeds": list(seeds), "runs": list(map(str, paths))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("phase", choices=("smoke", "panel", "long"))
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--authoring", type=Path)
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    commit = bind_version(args.root)
    specs = []
    if args.phase in ("panel", "smoke"):
        selected = PANEL if args.phase == "panel" else (PANEL[1], PANEL[5], PANEL[8])
        arms = ARMS if args.phase == "panel" else {key: (396,) for key in ("A", "C", "BC")}
        for i, family in enumerate(selected):
            diagnostic = "pregrasp" if PANEL.index(family) % 2 == 0 else "postgrasp"
            source, audit = family_inputs(family, diagnostic)
            specs.extend((family.case, arm, seeds, source, audit) for arm, seeds in arms.items())
        # Full A/C first. Extras were assigned before observing any terminal.
        specs.sort(key=lambda spec: spec[1] not in {"A", "C"})
    else:
        for p in sorted((args.authoring / "public").glob("*/registration.json")):
            registration = read_json(p)
            suite, task = registration["scope"].split(":")
            name = p.parent.name
            frozen = args.authoring / "frozen" / f"{name}.py"
            case = Case(name, "libero-pro", suite, int(task), ("natural", "natural"), 2200)
            labels = p.with_name("labels.txt")
            bindings = LONG_STABLE_BINDINGS[name] if labels.is_file() else LONG_BINDINGS[name]
            targets = [label for label, native in bindings.items() if native in LONG_TARGETS[name]]
            audit = {"scope": case.scope, "diagnostic": None, "bindings": bindings,
                     "required": {"released": targets, "preserve_position": []}}
            source = frozen.read_text(encoding="utf-8") if frozen.is_file() else None
            specs.append((case, "C", registration["replay_seeds"], source, audit))
    registration = [{"lineage": c.name, "scope": c.scope, "arm": a, "seeds": list(s), "budget": c.max_steps,
                     "program": p, "audit": d} for c, a, s, p, d in specs]
    path = args.root / "registration.json"
    if path.is_file() and read_json(path) != registration:
        parser.error("registration differs from the frozen panel")
    atomic_json(path, registration)
    for case, _, _, _, audit in specs:
        audit_path = args.root / "audit-inputs" / f"{case.name}.json"
        audit_path.parent.mkdir(exist_ok=True)
        if not audit_path.exists():
            atomic_json(audit_path, audit)
    results = {}
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        jobs = {}
        for spec in specs:
            case, arm, seeds, source, _ = spec
            if source is None:
                results[case.name, arm] = {"lineage": case.name, "arm": arm, "seeds": list(seeds),
                                           "status": "generation_failed", "runs": []}
            else:
                jobs[pool.submit(execute, args.root, *spec, args.workers, commit)] = spec
        atomic_json(args.root / "completed-blocks.json", [results[key] for key in sorted(results)])
        for future in as_completed(jobs):
            case, arm, *_ = jobs[future]
            try:
                results[case.name, arm] = future.result()
            except Exception as exc:
                results[case.name, arm] = {"lineage": case.name, "arm": arm, "error": str(exc)}
            atomic_json(args.root / "completed-blocks.json", [results[key] for key in sorted(results)])


LONG_BINDINGS = {
    "libero_10_swap-0": {
        "open woven basket with a white liner on the right": "basket_1",
        "alphabet soup can with a blue and yellow label behind the orange bottle": "alphabet_soup_1",
        "tomato sauce can with a red and green label at the front left": "tomato_sauce_1",
    },
    "libero_10_swap-2": {"silver moka pot on the left": "moka_pot_1",
                        "round coil burner on the silver stovetop": "flat_stove_1",
                        "black frying pan in front of the stove": "chefmate_8_frypan_1"},
    "libero_10_task-4": {"white textured mug": "porcelain_mug_1", "yellow and white mug": "white_yellow_mug_1",
                        "left red-striped plate": "plate_1", "right red-striped plate": "plate_2"},
    "libero_10_swap-5": {"upright black book in the foreground": "black_book_1",
                        "rear middle compartment of the brown desktop caddy": "site:desk_caddy_1_back_contain_region"},
    "libero_10_task-6": {"red floral mug": "red_coffee_mug_1", "white plate with red rings": "plate_1",
                        "small rectangular chocolate pudding package": "chocolate_pudding_1"},
    "libero_10_task-7": {"red ketchup bottle with a gray cap behind the cans": "ketchup_1",
                        "small blue and white cream cheese box left of the basket": "cream_cheese_1",
                        "open woven basket with a white liner on the right": "basket_1"},
}

LONG_STABLE_BINDINGS = {
    "libero_10_swap-0": {"woven basket with white liner": "basket_1", "alphabet soup can": "alphabet_soup_1",
                        "tomato sauce can": "tomato_sauce_1"},
    "libero_10_swap-2": {"silver moka pot": "moka_pot_1", "round stove burner": "flat_stove_1",
                        "stove knob": "flat_stove_1"},
    "libero_10_swap-5": {"black book": "black_book_1",
                        "back compartment of desk caddy": "site:desk_caddy_1_back_contain_region"},
    "libero_10_task-4": {"white textured mug": "porcelain_mug_1", "yellow and white mug": "white_yellow_mug_1",
                        "left red-striped plate": "plate_1", "right red-striped plate": "plate_2"},
    "libero_10_task-6": {"red floral mug": "red_coffee_mug_1", "white plate with red rings": "plate_1",
                        "chocolate pudding package": "chocolate_pudding_1"},
    "libero_10_task-7": {"ketchup bottle": "ketchup_1", "cream cheese box": "cream_cheese_1",
                        "woven basket with white liner": "basket_1"},
}

LONG_TARGETS = {
    "libero_10_swap-0": {"alphabet_soup_1", "tomato_sauce_1"},
    "libero_10_swap-2": {"moka_pot_1"},
    "libero_10_swap-5": {"black_book_1"},
    "libero_10_task-4": {"porcelain_mug_1", "white_yellow_mug_1"},
    "libero_10_task-6": {"red_coffee_mug_1", "chocolate_pudding_1"},
    "libero_10_task-7": {"ketchup_1", "cream_cheese_1"},
}

if __name__ == "__main__":
    main()
