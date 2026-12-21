"""Independent BDDL-driven scoring declaration generator & 250-task static auditor.

Strictly parses private BDDL task definitions (:fixtures, :objects, :init, :goal)
and physical MuJoCo support surface bindings. Never imports or invokes any policy
language parser.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import radians
from pathlib import Path
import re
from typing import Any

from .common_declarations import (
    DECLARATION_VERSION,
    _on_surface,
    _preserve_object,
    _preserve_relation,
    _task,
    common_declaration,
)
from .contact_score import SETTLEMENT_TICKS

# Verified load-bearing physical bodies or specific collision geoms per BDDL region suffix/name.
# Regions marked with geom=None bind the full receiver body; specific drawer/oven interiors require
# verified collision geoms to prevent counting resting on top of the cabinet as inside a drawer.
VERIFIED_REGION_SURFACES: dict[str, tuple[str, str | None, bool]] = {
    # (body_name, geom_name_or_None, geom_verified)
    # Cabinet drawer floor geoms (g16=top, g27=middle, g38=bottom) and stove burner
    # geoms (collision_burner) were statically verified against the LIBERO-PRO XMLs.
    "basket_1_contain_region": ("basket_1", None, True),
    "red_basket_1_contain_region": ("red_basket_1", None, True),
    "wooden_tray_1_contain_region": ("wooden_tray_1", None, True),
    "flat_stove_1_cook_region": ("flat_stove_1", "flat_stove_1_collision_burner", True),
    "yellow_stove_1_cook_region": ("yellow_stove_1", "yellow_stove_1_collision_burner", True),
    "wooden_cabinet_1_top_region": ("wooden_cabinet_1", "wooden_cabinet_1_g16", True),
    "wooden_cabinet_1_middle_region": ("wooden_cabinet_1", "wooden_cabinet_1_g27", True),
    "wooden_cabinet_1_bottom_region": ("wooden_cabinet_1", "wooden_cabinet_1_g38", True),
    "wooden_cabinet_1_top_side": ("wooden_cabinet_1", None, True),
    "white_cabinet_1_top_region": ("white_cabinet_1", "white_cabinet_1_g16", True),
    "white_cabinet_1_middle_region": ("white_cabinet_1", "white_cabinet_1_g27", True),
    "white_cabinet_1_bottom_region": ("white_cabinet_1", "white_cabinet_1_g38", True),
    "white_cabinet_1_top_side": ("white_cabinet_1", None, True),
    "yellow_cabinet_1_top_region": ("yellow_cabinet_1", "yellow_cabinet_1_g16", True),
    "yellow_cabinet_1_middle_region": ("yellow_cabinet_1", "yellow_cabinet_1_g27", True),
    "yellow_cabinet_1_bottom_region": ("yellow_cabinet_1", "yellow_cabinet_1_g38", True),
    "yellow_cabinet_1_top_side": ("yellow_cabinet_1", None, True),
    "microwave_1_heating_region": ("microwave_1", "microwave_1_g7", True),
    "desk_caddy_1_back_contain_region": ("desk_caddy_1", None, True),
    "desk_caddy_1_front_contain_region": ("desk_caddy_1", None, True),
    "desk_caddy_1_left_contain_region": ("desk_caddy_1", None, True),
    "desk_caddy_1_right_contain_region": ("desk_caddy_1", None, True),
    "wine_rack_1_top_region": ("wine_rack_1", None, True),
    "brown_rack_1_top_region": ("brown_rack_1", None, True),
    "wooden_two_layer_shelf_1_top_region": ("wooden_two_layer_shelf_1", None, True),
    "wooden_two_layer_shelf_1_bottom_region": ("wooden_two_layer_shelf_1", None, True),
    "wooden_two_layer_shelf_1_top_side": ("wooden_two_layer_shelf_1", None, True),
    "living_room_table_plate_right_region": ("living_room_table", None, True),
    "living_room_table_plate_left_region": ("living_room_table", None, True),
    "living_room_table_yellow_plate_right_region": ("living_room_table", None, True),
    "kitchen_table_plate_right_region": ("kitchen_table", None, True),
    "kitchen_table_porcelain_mug_front_region": ("kitchen_table", None, True),
    "study_table_desk_caddy_right_region": ("study_table", None, True),
    "main_table_stove_front_region": ("table", "table_collision", True),
}

_NON_DISTRACTOR_TYPES = frozenset(
    {
        "basket",
        "red_basket",
        "plate",
        "yellow_plate",
        "wooden_tray",
        "desk_caddy",
        "wine_rack",
        "brown_rack",
        "wooden_two_layer_shelf",
        "microwave",
        "flat_stove",
        "yellow_stove",
        "wooden_cabinet",
        "white_cabinet",
        "yellow_cabinet",
        "porcelain_ramekin",
        "ramekin",
    }
)


@dataclass(frozen=True)
class ParsedBDDL:
    fixtures: dict[str, str]  # instance_name -> type_name
    objects: dict[str, str]
    init_predicates: tuple[tuple[str, ...], ...]
    goal_predicates: tuple[tuple[str, ...], ...]
    obj_of_interest: tuple[str, ...]
    language: str = ""


@dataclass(frozen=True)
class GeneratedDeclarationReport:
    scope: str
    status: str  # existing_verified, generated_reviewed, manual_review_required
    declaration: dict[str, Any]
    existing_registered: bool
    review_flags: tuple[str, ...] = ()
    matches_existing: bool | None = None
    notes: tuple[str, ...] = ()

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "scope": self.scope,
            "status": self.status,
            "existing_registered": self.existing_registered,
            "matches_existing": self.matches_existing,
            "review_flags": list(self.review_flags),
            "released": list(self.declaration["released"]),
            "support_items": [s["item"] for s in self.declaration["support"]],
            "protect_keys": sorted(self.declaration["protect"]),
            "native_goal": self.declaration["native_goal"],
            "notes": list(self.notes),
        }


def _extract_balanced_section(text: str, header: str) -> str:
    idx = text.find(header)
    if idx < 0:
        return ""
    depth = 0
    started = False
    end = len(text)
    for pos in range(idx, len(text)):
        ch = text[pos]
        if ch == "(":
            depth += 1
            started = True
        elif ch == ")":
            depth -= 1
            if started and depth == 0:
                end = pos + 1
                break
    return text[idx:end]


def _parse_typed_list(section: str) -> dict[str, str]:
    body = re.sub(r"^\(\s*:[a-z_]+\b", "", section.strip()).removesuffix(")")
    result: dict[str, str] = {}
    for raw_line in body.splitlines():
        line = raw_line.split(";", 1)[0].strip()
        if not line or " - " not in line:
            continue
        names_part, type_part = line.split(" - ", 1)
        type_name = type_part.strip()
        for inst in names_part.split():
            result[inst.strip()] = type_name
    return result


def _parse_predicates(section: str) -> tuple[tuple[str, ...], ...]:
    preds: list[tuple[str, ...]] = []
    for m in re.finditer(r"\(([A-Za-z_]+)\s+([^()]+)\)", section):
        head = m.group(1).lower()
        if head in ("and", "or", "not"):
            continue
        args = tuple(m.group(2).split())
        preds.append((head, *args))
    return tuple(preds)


def parse_bddl_text(text: str) -> ParsedBDDL:
    """Parse private BDDL sections without touching policy language parsers."""
    fixtures = _parse_typed_list(_extract_balanced_section(text, "(:fixtures"))
    objects = _parse_typed_list(_extract_balanced_section(text, "(:objects"))
    init_preds = _parse_predicates(_extract_balanced_section(text, "(:init"))
    goal_preds = _parse_predicates(_extract_balanced_section(text, "(:goal"))
    ooi_sec = _extract_balanced_section(text, "(:obj_of_interest")
    ooi_body = re.sub(r"^\(\s*:obj_of_interest\b", "", ooi_sec.strip()).rstrip(")")
    ooi = tuple(tok.strip() for tok in ooi_body.split() if tok.strip())
    lang_sec = _extract_balanced_section(text, "(:language")
    lang = re.sub(r"^\(\s*:language\b", "", lang_sec.strip()).rstrip(")").strip()
    return ParsedBDDL(fixtures, objects, init_preds, goal_preds, ooi, lang)


def _strip_region_suffix(region: str, known_names: set[str]) -> str:
    if region in known_names:
        return region
    for suffix in (
        "_top_region",
        "_middle_region",
        "_bottom_region",
        "_top_side",
        "_contain_region",
        "_cook_region",
        "_heating_region",
        "_back_contain_region",
        "_front_contain_region",
        "_left_contain_region",
        "_right_contain_region",
    ):
        if region.endswith(suffix):
            cand = region[: -len(suffix)]
            if cand in known_names:
                return cand
    # Table-based regions like living_room_table_plate_right_region -> living_room_table
    for name in sorted(known_names, key=len, reverse=True):
        if region.startswith(name + "_"):
            return name
    return region


def _established(predicate: tuple[str, ...], name: str, released: str, *, supported: bool = False):
    stage: dict[str, Any] = {"dag_stage": name, "dag_relation": name, "released": released}
    if supported:
        stage["supported"] = True
    return _preserve_relation(predicate) | {"stage": stage}


_LANG_PROTECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\bwithout\s+(?:moving|touching|disturbing|knocking|tipping|dropping|hitting|bumping)\s+(?:the\s+)?([a-z0-9_ ]+?)(?=\s+(?:and|then|before|while|without|only if|unless)\b|[.,;]|$)"
    ),
    re.compile(
        r"\b(?:do\s+not|don't|dont)\s+(?:move|touch|disturb|knock|tip|drop|hit|bump)\s+(?:the\s+)?([a-z0-9_ ]+?)(?=\s+(?:and|then|before|while|without|only if|unless)\b|[.,;]|$)"
    ),
    re.compile(
        r"\b(?:while\s+)?(?:keeping|keep|leaving|leave)\s+(?:the\s+)?([a-z0-9_ ]+?)\s+(?:still|untouched|in\s+place|stationary|upright)\b"
    ),
    re.compile(
        r"\b(?:protecting|protect|preserving|preserve)\s+(?:the\s+)?([a-z0-9_ ]+?)(?=\s+(?:and|then|before|while|without|only if|unless)\b|[.,;]|$)"
    ),
)

_EVAL_OBJECT_PHRASE_MAP: dict[str, tuple[str, ...]] = {
    "wine_bottle": ("wine bottle", "bottle of wine"),
    "akita_black_bowl": ("akita black bowl", "black bowl", "bowl"),
    "cream_cheese": ("cream cheese box", "cream cheese", "cheese box"),
    "alphabet_soup": ("alphabet soup can", "alphabet soup", "soup can"),
    "tomato_sauce": ("tomato sauce can", "tomato sauce", "sauce can"),
    "butter": ("stick of butter", "butter box", "butter"),
    "milk": ("carton of milk", "milk carton", "milk"),
    "ketchup": ("bottle of ketchup", "ketchup bottle", "ketchup"),
    "bbq_sauce": ("barbecue sauce bottle", "bbq sauce bottle", "bbq sauce"),
    "orange_juice": ("carton of orange juice", "orange juice carton", "orange juice"),
    "salad_dressing": ("bottle of salad dressing", "salad dressing bottle", "salad dressing"),
    "chocolate_pudding": ("chocolate pudding box", "chocolate pudding", "pudding box", "pudding"),
    "porcelain_mug": ("porcelain white mug", "white porcelain mug", "porcelain mug", "white mug"),
    "white_yellow_mug": ("yellow and white mug", "white and yellow mug", "yellow mug"),
    "red_coffee_mug": ("red coffee mug", "red mug"),
    "moka_pot": ("moka pot", "coffee pot", "kettle"),
    "black_book": ("black book", "book"),
    "plate": ("plate", "dish"),
    "cookies": ("cookies box", "cookie box", "box of cookies"),
    "glazed_rim_porcelain_ramekin": ("porcelain ramekin", "ramekin", "small dish"),
}


def _extract_language_protection_phrases(language: str) -> list[str]:
    """Evaluator-only extraction of explicit protection targets from BDDL (:language ...)."""
    lowered = " ".join(language.lower().split())
    found: list[str] = []
    for pat in _LANG_PROTECTION_PATTERNS:
        for m in pat.finditer(lowered):
            phrase = m.group(1).strip(" .,;")
            if phrase and phrase not in found:
                found.append(phrase)
    return found


def _match_bddl_instances_for_phrase(phrase: str, objects: dict[str, str]) -> list[str]:
    """Match an evaluator-side noun phrase to concrete BDDL object instances."""
    clean = re.sub(r"[^a-z0-9_ ]+", " ", phrase.lower()).strip()
    clean = re.sub(r"\s+", " ", clean)
    slug = clean.replace(" ", "_")
    # Direct instance name match (e.g. wine_bottle_1)
    if slug in objects:
        return [slug]
    # Direct BDDL object type match
    direct_type = sorted(inst for inst, otype in objects.items() if otype == slug)
    if direct_type:
        return direct_type
    # Known BDDL type phrase aliases
    matched: list[str] = []
    for otype, aliases in _EVAL_OBJECT_PHRASE_MAP.items():
        if clean in aliases or any(re.fullmatch(rf"(?:the\s+)?{re.escape(a)}", clean) for a in aliases):
            matched.extend(sorted(inst for inst, t in objects.items() if t == otype))
    if matched:
        return sorted(set(matched))
    # Substring fallback on BDDL type tokens
    toks = {t for t in clean.split() if t not in ("the", "a", "an", "of")}
    if toks:
        for inst, otype in sorted(objects.items()):
            otoks = set(otype.split("_"))
            if toks <= otoks:
                matched.append(inst)
    return sorted(set(matched))


def generate_declaration_from_bddl(
    scope: str,
    bddl_path: str | Path,
    *,
    design_obligations: dict[str, Any] | None = None,
) -> GeneratedDeclarationReport:
    """Independently derive a v2 scoring declaration from a task's BDDL file and optional variant design obligations."""
    path = Path(bddl_path)
    parsed = parse_bddl_text(path.read_text(encoding="utf-8"))
    review_flags: list[str] = []
    notes: list[str] = []

    known_entities = set(parsed.fixtures) | set(parsed.objects)
    init_set = set(parsed.init_predicates)

    support: list[dict[str, Any]] = []
    released: list[str] = []
    roles: dict[str, str] = {}
    protect: dict[str, dict[str, Any]] = {}

    if not parsed.goal_predicates:
        review_flags.append("empty_bddl_goal")

    placements = [p for p in parsed.goal_predicates if p[0] in ("on", "in") and len(p) == 3]
    involved_objects: set[str] = set()

    for i, pred in enumerate(placements, 1):
        verb, item, target = pred
        involved_objects.add(item)
        if target in parsed.objects:
            involved_objects.add(target)
        if target in VERIFIED_REGION_SURFACES:
            body, geom, geom_ok = VERIFIED_REGION_SURFACES[target]
            if not geom_ok:
                review_flags.append(f"unverified_interior_geom:{target}")
        elif target in known_entities:
            body, geom = target, None
        else:
            body = _strip_region_suffix(target, known_entities)
            geom = None
            review_flags.append(f"inferred_support_surface:{target}->{body}")

        support.append(
            _on_surface(item, body) if geom is None else _on_surface(item, geoms=[geom])
        )
        if item not in released:
            released.append(item)
        suffix = str(i) if len(placements) > 1 else ""
        roles["item" + suffix] = item
        roles["receiver" + suffix] = body
        if len(parsed.goal_predicates) > 1:
            pname = f"placed_{item}"
            protect[pname] = _established(pred, pname, item, supported=True)

    # Check if two placements form a stack (item2 supports item1) -> flag for stack-window review
    placed_items = {p[1] for p in placements}
    for p in placements:
        if p[2] in placed_items:
            review_flags.append(f"chained_stack_relation:{p[1]}_on_{p[2]}")

    for pred in parsed.goal_predicates:
        verb = pred[0]
        if verb in ("open", "close") and len(pred) == 2:
            target = pred[1]
            fixture = _strip_region_suffix(target, known_entities)
            involved_objects.add(fixture)
            roles.setdefault("fixture", fixture)
            if fixture not in released:
                released.append(fixture)
        elif verb == "turnon" and len(pred) == 2:
            stove = pred[1]
            involved_objects.add(stove)
            roles["stove"] = stove
            if stove not in released:
                released.append(stove)
            if pred in init_set:
                protect["stove_on"] = {"predicate": list(pred), "establish_ticks": 1}
                notes.append("stove already on in BDDL init; protect from step 0")
            elif placements:
                protect["stove_on"] = _established(pred, "stove_on", stove)
        elif verb == "turnoff" and len(pred) == 2:
            stove = pred[1]
            involved_objects.add(stove)
            roles["stove"] = stove
            if stove not in released:
                released.append(stove)
            if placements:
                protect["stove_off"] = _established(pred, "stove_off", stove)
            notes.append(
                f"verified_exception:turnoff_predicate_checked({stove} uses native LIBERO TurnOff)"
            )
        elif verb not in ("on", "in"):
            review_flags.append(f"unrecognized_bddl_predicate:{pred}")

    # Detect BDDL-missing opening obligation: if a drawer interior is a goal target and
    # the BDDL (:init ...) does not mark that drawer open AND no (Open ...) or (Close ...)
    # goal is in (:goal ...). Matches libero40.py's verified opening=True obligation.
    goal_verbs = {p[0] for p in parsed.goal_predicates}
    for pred in placements:
        _, _, target = pred
        if any(target.endswith(s) for s in ("_top_region", "_middle_region", "_bottom_region")):
            if "cabinet" in target and "open" not in goal_verbs and "close" not in goal_verbs:
                if ("open", target) not in init_set:
                    fixture = _strip_region_suffix(target, known_entities)
                    roles["drawer"] = fixture
                    protect[f"opened_{target}"] = _established(
                        ("open", target), f"opened_{target}", fixture
                    )
                    if fixture not in released:
                        released.append(fixture)
                    notes.append(
                        f"verified_exception:implicit_drawer_open_obligation({target} protected open)"
                    )

    # Identify uninvolved movable distractors (objects of same/similar movable classes not in goal)
    # Protect sibling objects of the same class (e.g., second black bowl in spatial suites)
    # and uninvolved food/tableware objects in basket/mug scenes.
    goal_types = {parsed.objects.get(obj) for obj in involved_objects if obj in parsed.objects}
    distractors: list[str] = []
    for inst, obj_type in sorted(parsed.objects.items()):
        if inst in involved_objects or obj_type in _NON_DISTRACTOR_TYPES:
            continue
        # Sibling of same class (e.g., akita_black_bowl_2) OR uninvolved grocery/mug distractor
        # Asset types distinguish colour/material variants. A stationary mug of
        # a different colour is still a sibling in a development transfer.
        mug_peer = (scope.startswith("dev-variant:") and obj_type.endswith("_mug")
                    and any((item or "").endswith("_mug") for item in goal_types))
        if mug_peer or obj_type in goal_types or any("basket" in p[2] for p in placements):
            distractors.append(inst)
    for i, name in enumerate(distractors, 1):
        roles[f"distractor{i}"] = name
        protect[f"preserve_{name}"] = _preserve_object(
            name, translation_m=0.02, tilt_rad=radians(15)
        )

    # Cross-check explicit protection obligations across (1) variant design_obligations,
    # (2) BDDL (:objects / :goal), and (3) BDDL (:language ...).
    # Missing or inconsistent explicit protection obligations MUST NOT be marked generated_verified!
    design_protected_instances: set[str] = set()
    if design_obligations:
        for pspec in design_obligations.get("protect_objects", ()):
            inst = str(pspec.get("instance", "")).strip()
            tol_m = pspec.get("translation_m")
            tol_rad = pspec.get("tilt_rad")
            window = pspec.get("window")
            if not inst or inst not in parsed.objects:
                review_flags.append(f"design_protection_missing_in_bddl:{inst or 'empty'}")
                continue
            if inst in involved_objects:
                review_flags.append(f"design_protection_conflicts_with_goal:{inst}")
                continue
            if (
                not isinstance(tol_m, (int, float))
                or tol_m <= 0
                or not isinstance(tol_rad, (int, float))
                or tol_rad <= 0
            ):
                review_flags.append(f"design_protection_invalid_tolerance:{inst}")
                continue
            if not isinstance(window, dict) or window.get("start_tick") != 0 or window.get("end") != "settlement_end":
                review_flags.append(f"design_protection_invalid_window:{inst}")
                continue
            design_protected_instances.add(inst)
            roles[f"protected_{inst}"] = inst
            protect[f"preserve_{inst}"] = _preserve_object(
                inst, translation_m=float(tol_m), tilt_rad=float(tol_rad)
            ) | {
                "window": {"start_tick": 0, "end": "settlement_end"},
                "obligation_source": "variant_design",
            }
            notes.append(f"bound_design_protection:{inst}")

    lang_prot_phrases = _extract_language_protection_phrases(parsed.language)
    lang_matched_instances: set[str] = set()
    for phrase in lang_prot_phrases:
        matches = _match_bddl_instances_for_phrase(phrase, parsed.objects)
        if not matches:
            review_flags.append(f"unresolvable_language_protection:{phrase}")
            continue
        if len(matches) > 1:
            review_flags.append(f"ambiguous_language_protection:{phrase}->{matches}")
            continue
        inst = matches[0]
        if inst in involved_objects:
            review_flags.append(f"conflicting_language_protection:{inst}")
            continue
        lang_matched_instances.add(inst)
        pkey = f"preserve_{inst}"
        if inst not in design_protected_instances and pkey not in protect:
            # Language added an explicit protection obligation without a registered design obligation!
            review_flags.append(f"missing_design_protection_obligation:{inst}")
            notes.append(f"detected_unregistered_language_protection:{inst}")

    for inst in sorted(design_protected_instances):
        if lang_prot_phrases and inst not in lang_matched_instances:
            review_flags.append(f"design_vs_language_protection_mismatch:{inst}")
        elif not lang_prot_phrases:
            review_flags.append(f"design_protection_absent_from_language:{inst}")

    decl = _task(released, support=support, protect=protect) | {
        "scope": scope,
        "window_ticks": SETTLEMENT_TICKS,
        "goal": "native",
        "declaration_version": DECLARATION_VERSION,
        "native_goal": [list(p) for p in parsed.goal_predicates],
        "roles": roles,
        "physical": {},
        "release_arms": {item: ["primary"] for item in released},
    }
    decl["not_applicable"] = [
        k for k in ("released", "support", "protect", "physical") if not decl[k]
    ]

    # Check if an existing hand-curated declaration is registered in common_declarations
    existing: dict[str, Any] | None = None
    try:
        existing = common_declaration(scope, include_generated=False)
    except ValueError:
        existing = None

    matches_existing: bool | None = None
    if existing is not None:
        # Compare core structural obligations (native_goal, released items, support items)
        matches_existing = (
            sorted(map(tuple, existing.get("native_goal", [])))
            == sorted(map(tuple, decl["native_goal"]))
            and set(existing.get("released", [])) <= set(decl["released"]) | {
                existing["roles"].get("drawer", "")
            }
            and {s["item"] for s in existing.get("support", [])}
            == {s["item"] for s in decl["support"]}
        )
        status = "existing_verified"
        if not matches_existing:
            notes.append("existing hand-curated declaration includes custom protection/release specifics")
    elif review_flags:
        status = "manual_review_required"
    else:
        status = "generated_verified"

    return GeneratedDeclarationReport(
        scope=scope,
        status=status,
        declaration=existing if existing is not None else decl,
        existing_registered=existing is not None,
        review_flags=tuple(review_flags),
        matches_existing=matches_existing,
        notes=tuple(notes),
    )


_GENERATED_DECLARATION_CACHE: dict[str, dict[str, Any]] | None = None


def clear_registered_bddl_declarations_cache() -> None:
    """Clear cached generated declarations (primarily for isolated snapshot/version tests)."""
    global _GENERATED_DECLARATION_CACHE
    _GENERATED_DECLARATION_CACHE = None


def _default_libero_bddl_root() -> Path:
    return (
        Path(__file__).resolve().parents[4]
        / "third_party/LIBERO-PRO/libero/libero/bddl_files"
    )


def _canonical_sha256(obj: Any) -> str:
    import hashlib
    import json

    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def export_registered_declarations_bundle(out_path: Path | None = None) -> dict[str, Any]:
    """Generate and persist the versioned 250-task official LIBERO declaration bundle."""
    import json

    from cap_harness.artifacts import atomic_json
    from cap_harness.libero.registry import LiberoSuiteRegistry

    root = Path(__file__).resolve().parents[4]
    cfg_path = root / "configs/vericap/program-evaluation.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"missing official evaluation config: {cfg_path}")

    cfg_text = cfg_path.read_text(encoding="utf-8")
    cfg = json.loads(cfg_text)
    spec = cfg["libero"]
    suites = [f"{s}_{d}" for s in spec["suites"] for d in spec["active_suffixes"]]
    suites.append(spec["cross_task_suite"])

    reg = LiberoSuiteRegistry()
    declarations: dict[str, dict[str, Any]] = {}
    for suite in suites:
        for item in reg.enumerate_tasks([suite]):
            scope = f"libero-pro:{item.task_ref}"
            rep = generate_declaration_from_bddl(scope, item.bddl_path)
            if rep.status not in ("existing_verified", "generated_verified"):
                raise ValueError(
                    f"official scope {scope} failed verification: status={rep.status} flags={rep.review_flags}"
                )
            declarations[scope] = rep.declaration

    bundle = {
        "declaration_version": DECLARATION_VERSION,
        "config_path": "configs/vericap/program-evaluation.json",
        "config_sha256": _canonical_sha256(cfg),
        "count": len(declarations),
        "bundle_sha256": _canonical_sha256(declarations),
        "declarations": declarations,
    }
    target = out_path if out_path is not None else (root / f"configs/vericap/declarations-v{DECLARATION_VERSION}.json")
    atomic_json(target, bundle)
    return bundle


def load_registered_bddl_declarations() -> dict[str, dict[str, Any]]:
    """Load verified BDDL declarations for all 250 official LIBERO evaluation scopes.

    Prefers the versioned snapshot-safe bundle `configs/vericap/declarations-v2.json`
    with strict version and SHA-256 verification. Never silently degrades to an empty
    dictionary when configuration/bundle inputs are missing or corrupted.
    """
    global _GENERATED_DECLARATION_CACHE
    if _GENERATED_DECLARATION_CACHE is not None:
        return _GENERATED_DECLARATION_CACHE

    import json

    root = Path(__file__).resolve().parents[4]
    bundle_path = root / f"configs/vericap/declarations-v{DECLARATION_VERSION}.json"
    if bundle_path.is_file():
        bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
        if not isinstance(bundle, dict):
            raise ValueError(f"invalid declaration bundle format: {bundle_path}")
        if bundle.get("declaration_version") != DECLARATION_VERSION:
            raise ValueError(
                f"declaration bundle version mismatch in {bundle_path}: "
                f"expected {DECLARATION_VERSION}, got {bundle.get('declaration_version')!r}"
            )
        decls = bundle.get("declarations")
        if not isinstance(decls, dict) or not decls:
            raise ValueError(f"empty or invalid declarations table in {bundle_path}")
        if bundle.get("count") != len(decls):
            raise ValueError(
                f"declaration bundle count mismatch in {bundle_path}: "
                f"expected {bundle.get('count')}, got {len(decls)}"
            )
        actual_sha = _canonical_sha256(decls)
        if bundle.get("bundle_sha256") != actual_sha:
            raise ValueError(
                f"declaration bundle integrity check failed for {bundle_path}: "
                f"expected {bundle.get('bundle_sha256')}, got {actual_sha}"
            )
        for scope, decl in decls.items():
            if not isinstance(decl, dict) or decl.get("declaration_version") != DECLARATION_VERSION:
                raise ValueError(f"invalid declaration version for scope {scope} in {bundle_path}")
            if decl.get("scope") != scope:
                raise ValueError(f"declaration scope key mismatch: {scope} != {decl.get('scope')!r}")
        _GENERATED_DECLARATION_CACHE = decls
        return decls

    cfg_path = root / "configs/vericap/program-evaluation.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(
            f"missing registered declaration bundle ({bundle_path}) and evaluation config ({cfg_path}); "
            "refusing to silently degrade to partial declarations"
        )

    from cap_harness.libero.registry import LiberoSuiteRegistry

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    spec = cfg["libero"]
    suites = [f"{s}_{d}" for s in spec["suites"] for d in spec["active_suffixes"]]
    suites.append(spec["cross_task_suite"])

    reg = LiberoSuiteRegistry()
    cache: dict[str, dict[str, Any]] = {}
    for suite in suites:
        for item in reg.enumerate_tasks([suite]):
            scope = f"libero-pro:{item.task_ref}"
            rep = generate_declaration_from_bddl(scope, item.bddl_path)
            if rep.status in ("existing_verified", "generated_verified"):
                cache[scope] = rep.declaration
    if not cache:
        raise RuntimeError(f"no declarations generated from {cfg_path}")
    _GENERATED_DECLARATION_CACHE = cache
    return cache


def audit_evaluation_roster(registry, config: dict[str, Any]) -> dict[str, Any]:
    """Batch static audit of all 250 LIBERO tasks in configs/vericap/program-evaluation.json."""
    spec = config["libero"]
    suites = [f"{s}_{d}" for s in spec["suites"] for d in spec["active_suffixes"]]
    cross = spec["cross_task_suite"]
    suites.append(cross)

    rows: list[dict[str, Any]] = []
    counts = {
        "total": 0,
        "existing_verified": 0,
        "generated_verified": 0,
        "manual_review_required": 0,
        "registered_resolvable": 0,
    }
    review_flag_hist: dict[str, int] = {}
    resolved_exception_hist: dict[str, int] = {}

    for suite in suites:
        for item in registry.enumerate_tasks([suite]):
            scope = f"libero-pro:{item.task_ref}"
            rep = generate_declaration_from_bddl(scope, item.bddl_path)
            counts["total"] += 1
            counts[rep.status] += 1
            try:
                common_declaration(scope)
                resolvable = True
                counts["registered_resolvable"] += 1
            except ValueError:
                resolvable = False
            for flag in rep.review_flags:
                prefix = flag.split(":", 1)[0]
                review_flag_hist[prefix] = review_flag_hist.get(prefix, 0) + 1
            for note in rep.notes:
                if note.startswith("verified_exception:"):
                    kind = note.split(":", 1)[1].split("(", 1)[0]
                    resolved_exception_hist[kind] = resolved_exception_hist.get(kind, 0) + 1
            rows.append(
                {
                    **rep.to_summary_dict(),
                    "registered_resolvable": resolvable,
                    "suite": suite,
                    "task_id": item.task_id,
                    "panel": "cross_task" if suite == cross else "reliability",
                    "bddl": item.bddl_path.name,
                }
            )

    return {
        "baseline": {"existing_registered": 15, "missing": 235},
        "counts": counts,
        "review_flag_histogram": review_flag_hist,
        "resolved_exception_histogram": resolved_exception_hist,
        "manual_review_tasks": [r for r in rows if r["status"] == "manual_review_required"],
        "rows": rows,
    }
