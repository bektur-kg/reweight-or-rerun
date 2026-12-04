"""Thin adapter around the pinned BFCL checkout in third_party/gorilla.

We read BFCL's task files directly and call BFCL's own checker, unmodified.
Only single-turn Python categories are supported so far.
"""

import json
import re
import sys
import types
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import jinja2

ROOT = Path(__file__).resolve().parents[2]
BFCL_ROOT = ROOT / "third_party" / "gorilla" / "berkeley-function-call-leaderboard"
DATA = BFCL_ROOT / "bfcl_eval" / "data"

_SINGLE = '{"name": <function-name>, "arguments": <args-json-object>}'
_DOUBLED = "{" + _SINGLE + "}"


@lru_cache(maxsize=None)
def _checker():
    """Import BFCL's ast_checker without installing BFCL's heavy dependencies.

    The checker module imports three things it does not need for Python tasks:
    the model registry (pulls in every vendor SDK) and the Java and JavaScript
    type converters (need tree-sitter). We replace those three with stubs.
    The checker code itself runs exactly as pinned.
    """
    if not BFCL_ROOT.is_dir():
        raise FileNotFoundError(f"BFCL checkout missing: {BFCL_ROOT} (see docs/pins.md)")
    if str(BFCL_ROOT) not in sys.path:
        sys.path.insert(0, str(BFCL_ROOT))

    registry = types.ModuleType("bfcl_eval.constants.model_config")
    # underscore_to_dot is an OpenAI-style name rewrite. Our local model keeps dots.
    registry.MODEL_CONFIG_MAPPING = defaultdict(
        lambda: types.SimpleNamespace(underscore_to_dot=False)
    )
    sys.modules.setdefault("bfcl_eval.constants.model_config", registry)

    def _unsupported(*args, **kwargs):
        raise NotImplementedError("only Python BFCL categories are supported")

    base = "bfcl_eval.eval_checker.ast_eval.type_convertor."
    for name in ("java_type_converter", "js_type_converter"):
        stub = types.ModuleType(base + name)
        setattr(stub, name, _unsupported)
        sys.modules.setdefault(base + name, stub)

    from bfcl_eval.constants.enums import Language
    from bfcl_eval.eval_checker.ast_eval.ast_checker import ast_checker

    return ast_checker, Language


def _find(path: Path, task_id: str) -> dict:
    with open(path) as f:  # BFCL files are JSON Lines despite the .json name
        for line in f:
            row = json.loads(line)
            if row["id"] == task_id:
                return row
    raise KeyError(f"{task_id} not in {path.name}")


def load_task(task_id: str) -> dict:
    """Load one task and its ground truth, e.g. load_task("simple_python_0")."""
    category = task_id.rsplit("_", 1)[0]
    name = f"BFCL_v4_{category}.json"
    task = _find(DATA / name, task_id)
    task["category"] = category
    task["ground_truth"] = _find(DATA / "possible_answer" / name, task_id)["ground_truth"]
    return task


def build_prompt(task: dict, chat_template: str) -> str:
    """Render the prompt with the chat template stored in the model file.

    Using the model's own template means we do not retype it by hand.
    """
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)
    env.filters["tojson"] = lambda value: json.dumps(value, ensure_ascii=False)
    tools = [{"type": "function", "function": f} for f in task["function"]]
    prompt = env.from_string(chat_template).render(
        messages=task["question"][0], tools=tools, add_generation_prompt=True
    )
    # The official Qwen2.5 template shows the call format with doubled braces.
    # BFCL's own Qwen handler shows single braces, and small models copy the
    # doubled ones into invalid JSON. We follow BFCL here.
    return prompt.replace(_DOUBLED, _SINGLE)


def parse_tool_calls(text: str):
    """Return [{name: arguments}, ...] or None if the output is not valid calls."""
    blocks = re.findall(r"<tool_call>\n(.*?)\n</tool_call>", text, re.DOTALL)
    if not blocks:
        return None
    calls = []
    for block in blocks:
        try:
            call = json.loads(block)
            calls.append({call["name"]: dict(call["arguments"])})
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            return None
    return calls


def list_task_ids(category: str) -> list[str]:
    """All task IDs of a category, in file order."""
    with open(DATA / f"BFCL_v4_{category}.json") as f:
        return [json.loads(line)["id"] for line in f]


# Python types that satisfy each BFCL schema type. BFCL accepts an int where
# a float is expected. bool is excluded from integer and float because in
# Python True is also an int.
_TYPES = {
    "string": (str,),
    "integer": (int,),
    "float": (int, float),
    "boolean": (bool,),
    "array": (list,),
    "tuple": (list,),
    "dict": (dict,),
}


def _type_ok(value, schema_type) -> bool:
    if schema_type not in _TYPES:  # "any" or a type we do not know: no check
        return True
    if isinstance(value, bool) and schema_type in ("integer", "float"):
        return False
    return isinstance(value, _TYPES[schema_type])


def failure_types(task: dict, model_output: str) -> dict:
    """Secondary outcomes by the draft rules of decision A9 (single-turn).

    missed_call:      the output has no <tool_call> block at all.
    out_of_list_tool: a call names a function that is not in the task's list.
    schema_invalid:   a <tool_call> block that is not valid JSON with a name and
                      an arguments object (an unclosed block counts), or a call
                      to a listed function with a missing required argument,
                      an unknown argument, or a value of the wrong type.
    The three are computed independently; one output can have several.
    """
    result = {"missed_call": False, "out_of_list_tool": False, "schema_invalid": False}
    if "<tool_call>" not in model_output:
        result["missed_call"] = True
        return result
    functions = {f["name"]: f["parameters"] for f in task["function"]}
    opened = model_output.count("<tool_call>")
    blocks = re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", model_output, re.DOTALL)
    if len(blocks) < opened:
        result["schema_invalid"] = True  # a block was never closed
    for block in blocks:
        try:
            call = json.loads(block)
            name, args = call["name"], call["arguments"]
        except (json.JSONDecodeError, KeyError, TypeError):
            result["schema_invalid"] = True
            continue
        if not isinstance(name, str) or not isinstance(args, dict):
            result["schema_invalid"] = True
            continue
        if name not in functions:
            result["out_of_list_tool"] = True
            continue
        props = functions[name].get("properties", {})
        missing = set(functions[name].get("required", [])) - set(args)
        unknown = set(args) - set(props)
        wrong = [k for k, v in args.items() if k in props and not _type_ok(v, props[k].get("type"))]
        if missing or unknown or wrong:
            result["schema_invalid"] = True
    return result


def score(task: dict, model_output: str) -> bool:
    """True if BFCL's checker accepts the output. Unparseable output is a failure."""
    calls = parse_tool_calls(model_output)
    if calls is None:
        return False
    ast_checker, Language = _checker()
    result = ast_checker(
        task["function"],
        calls,
        task["ground_truth"],
        Language.PYTHON,
        task["category"],
        "local",
    )
    return bool(result["valid"])
