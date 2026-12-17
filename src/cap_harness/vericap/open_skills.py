"""Bind frozen open callers to independently versioned restricted source."""

import inspect
from pathlib import Path

from cap_harness.artifacts import atomic_json

from .release import read_json


def skill_sources(path, *, indexed=None):
    """Resolve shared code from the same index as the author's source packet."""
    path = Path(path)
    definitions = read_json(path)
    if not isinstance(definitions, dict) or not definitions:
        raise ValueError('open skillset must bind at least one skill')
    for name, spec in definitions.items():
        if not name.isidentifier() or name.startswith('_') or set(spec) != {'version', 'source'}:
            raise ValueError('open skillset needs a public name, version and source for each skill')
        version = spec['version']
        if not isinstance(version, str) or not version.strip():
            raise ValueError(f'missing version for open skill {name!r}')
        source = path.parent / spec['source']
        if indexed is not None and source.resolve() not in indexed:
            raise ValueError(f'unindexed public skill source for {name}')
        yield name, version, source.read_text(encoding='utf-8')


def compile_skills(path, executor):
    from cap_harness.runtime import compile_program

    names = frozenset(executor.public_namespace())
    for name, version, source in skill_sources(path):
        compile_program(source, public_names=names)
        yield name, version, source, executor.shared_stage(source, 'skill')


def library_contract(path, executor):
    """Keep the exported contract free of filesystem paths and private evidence."""
    contract = {
        'skills': {name: {'version': version, 'arguments': str(inspect.signature(entry)),
                          'usage': inspect.getdoc(entry)}
                   for name, version, _, entry in compile_skills(path, executor)},
        'usage': 'Call vericap_skill(name, ...) with the listed arguments. Check the local result before continuing.',
        'checks': 'vericap_check(kind, label, camera=...) returns a dict with verdict (True, False or None), '
                  'reason and metrics. Anchor before movement with kind="anchor". Use the same label and camera '
                  'for holding, preserved or released. None means unresolved. A local check never scores the task.',
    }

    palm = contract["skills"].get("palm_clearance")
    if palm and palm["version"] == "geometry-v2":
        palm.update(
            arguments='(candidates, points, phase, suffix, *, apply_score, retry=0)',
            usage='Pass a list of candidate pose lists, shared points, "approach", and '
                  '"cabinet_top" or "drawer_and_close". apply_score=True ranks by risk, '
                  'False keeps the original order. Read decision["order"] for candidate '
                  'indices. Pass the first feasible target through vericap_skill("palm_clearance", '
                  'consume=decision["choice_id"], selected=index, target=target) before moving.',
        )
    return contract


def ranking(scores, apply_score, retry):
    """Keep stable ties and the caller's retry rotation even under a no-score intervention."""
    if type(apply_score) is not bool or type(retry) is not int or retry < 0:
        raise ValueError("invalid ranking switches")
    order = list(range(len(scores)))
    if apply_score:
        order.sort(key=scores.__getitem__)
    return order[retry:] + order[:retry]


def bind_open_skills(path, executor, tools, source_dir, *, usage=None, step=None):
    compiled, sources, versions = {}, {}, {}
    for name, version, source, entry in compile_skills(path, executor):
        compiled[name], sources[name], versions[name] = entry, source, version

    events = usage if usage is not None else []
    clock = step if step is not None else lambda: None
    choices = {}

    def execute(name, *args, **kwargs):
        event = {"name": name, "version": versions[name], "start_step": clock(), "returned": False}
        binding = inspect.signature(compiled[name]).bind(*args, **kwargs)
        for key in ("phase", "suffix", "reserve", "remaining", "nominal", "arm", "track_carry", "track_entry"):
            value = binding.arguments.get(key)
            if type(value) in (int, float, str, bool):
                event[key] = value
        events.append(event)
        try:
            result = compiled[name](*args, **kwargs)
            event["returned"] = True
            return result
        finally:
            event["end_step"] = clock()

    def rank(candidates, points, phase, suffix, *, apply_score, retry=0):
        if phase != "approach" or suffix not in ("drawer_and_close", "cabinet_top"):
            raise ValueError("unsupported scoring context")
        choice = len(choices) + 1
        outputs = []
        scores = []
        first = len(events)
        for i, poses in enumerate(candidates):
            score = execute("palm_clearance", poses, points, phase, suffix)
            output_id = f"{choice}.{i}"
            events[-1].update(output_id=output_id, score=score, choice_id=choice)
            outputs.append(output_id)
            scores.append(score)
        decision = dict(choice_id=choice, outputs=outputs, retry=retry, applied=apply_score,
                        before=ranking(scores, False, retry), order=ranking(scores, apply_score, retry))
        choices[choice] = decision
        if outputs:
            events[first]["decision"] = decision
        # The caller receives separate lists. It cannot mutate the evidence.
        return dict(choice_id=choice, order=list(decision["order"]), outputs=outputs.copy(), scores=scores)

    def consume(*, consume, selected, target):
        decision = choices.get(consume)
        if (type(consume) is not int or not decision or "selected" in decision
                or type(selected) is not int or selected not in decision["order"]):
            raise ValueError("unknown, invalid or consumed choice")
        decision.update(selected=selected, selected_output=decision["outputs"][selected],
                        request_step=clock())
        return target

    def invoke(name, *args, **kwargs):
        """Invoke a manifest-bound shared skill by its public name."""
        if name not in compiled:
            raise ValueError(f"unknown open skill: {name!r}")
        if name == "palm_clearance" and versions[name] == "geometry-v2":
            operation = consume if "consume" in kwargs else rank
            return operation(*args, **kwargs)
        if usage is None:
            return compiled[name](*args, **kwargs)
        return execute(name, *args, **kwargs)

    destination = source_dir / 'open-skills'
    destination.mkdir(parents=True, exist_ok=True)
    for name, source in sources.items():
        (destination / f'{name}.py').write_text(source, encoding='utf-8')
    atomic_json(destination / 'versions.json', versions)
    tools.add('vericap_skill', invoke, layer='vericap_stage', capability='vericap', public=True)
    return versions
