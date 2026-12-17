"""Check field access on statically identified public camera observations."""

import ast
from collections import Counter
from functools import cache

from vericap_aspire_public import CAMERA_FIELDS


def scope_nodes(body):
    for statement in body:
        yield statement
        if not isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            yield from scope_nodes(ast.iter_child_nodes(statement))


def unknown_camera_field(tree):
    """Return the first unknown field with provable CameraObservation provenance.

    Follow single bindings, observation mapping lookups and straightforward local
    helper calls. Other Python values, including dynamic or reassigned ones, are
    left to the existing compiler and runtime.
    """
    module = list(scope_nodes(tree.body))
    definitions = {node.name: node for node in module if isinstance(node, ast.FunctionDef)}
    module_stores = Counter(node.id for node in module if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store))
    module_stores.update(node.name for node in module if isinstance(node, ast.FunctionDef))
    active = set()
    invalid = set()

    @cache
    def analyze(function, arguments=()):
        if function in active:
            return None
        active.add(function)
        try:
            body = tree.body if function is None else function.body
            nodes = list(scope_nodes(body))
            stores = Counter(node.id for node in nodes if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store))
            stores.update(node.name for node in nodes if isinstance(node, ast.FunctionDef))
            if function is not None:
                params = function.args
                names = [arg.arg for arg in (*params.posonlyargs, *params.args, *params.kwonlyargs)]
                names.extend(arg.arg for arg in (params.vararg, params.kwarg) if arg is not None)
                stores.update(names)
            inferred = dict(arguments)
            assigned = {target.id: node.value for node in nodes if isinstance(node, ast.Assign)
                        for target in node.targets if isinstance(target, ast.Name)}
            resolving = set()

            @cache
            def value(node):
                if isinstance(node, ast.Name) and stores[node.id] == 1:
                    if node.id in inferred:
                        return inferred[node.id]
                    if node.id in assigned and node.id not in resolving:
                        resolving.add(node.id)
                        try:
                            return value(assigned[node.id])
                        finally:
                            resolving.remove(node.id)
                if isinstance(node, ast.Subscript) and not isinstance(node.slice, ast.Slice):
                    if value(node.value) == "cameras":
                        return "camera"
                if isinstance(node, ast.Attribute):
                    owner = value(node.value)
                    if owner == "observation" and node.attr == "cameras":
                        return "cameras"
                    if owner == "camera" and node.attr not in CAMERA_FIELDS:
                        invalid.add(node)
                if isinstance(node, ast.Call):
                    if isinstance(node.func, ast.Attribute) and node.func.attr == "get":
                        if value(node.func.value) == "cameras" and len(node.args) == 1 and not node.keywords:
                            return "camera"
                    if not isinstance(node.func, ast.Name):
                        return None
                    name = node.func.id
                    if name == "get_observation" and not stores[name] and not module_stores[name]:
                        return "observation"
                    if name in definitions and module_stores[name] == 1 and (function is None or not stores[name]):
                        callee = definitions[name]
                        if any(isinstance(arg, ast.Starred) for arg in node.args) or any(
                            keyword.arg is None for keyword in node.keywords
                        ):
                            return None
                        positional = (*callee.args.posonlyargs, *callee.args.args)
                        supplied = [(param.arg, value(arg)) for param, arg in zip(positional, node.args)]
                        supplied.extend((keyword.arg, value(keyword.value)) for keyword in node.keywords)
                        return analyze(callee, tuple(supplied))
                return None

            for node in nodes:
                if isinstance(node, (ast.Attribute, ast.Call)):
                    value(node)
            if function is not None and isinstance(body[-1], ast.Return):
                returned = {value(node.value) for node in nodes if isinstance(node, ast.Return)}
                if len(returned) == 1:
                    return returned.pop()
            return None
        finally:
            active.remove(function)

    analyze(None)
    for function in definitions.values():
        analyze(function)
    return min(invalid, key=lambda node: (node.lineno, node.col_offset), default=None)
