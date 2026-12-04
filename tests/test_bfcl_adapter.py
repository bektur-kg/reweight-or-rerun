import pytest

from ror import bfcl_adapter
from ror.bfcl_adapter import build_prompt, load_task, parse_tool_calls, score

# These tests need the pinned BFCL checkout (see docs/pins.md).
pytestmark = pytest.mark.skipif(
    not bfcl_adapter.BFCL_ROOT.is_dir(), reason="third_party/gorilla not cloned"
)

CORRECT = (
    '<tool_call>\n{"name": "calculate_triangle_area", '
    '"arguments": {"base": 10, "height": 5}}\n</tool_call>'
)


def test_load_task_has_question_functions_and_answer():
    task = load_task("simple_python_0")
    assert task["category"] == "simple_python"
    assert task["function"][0]["name"] == "calculate_triangle_area"
    assert task["ground_truth"][0]["calculate_triangle_area"]["base"] == [10]


def test_unknown_task_raises():
    with pytest.raises(KeyError):
        load_task("simple_python_999999")


def test_reference_answer_scores_true():
    assert score(load_task("simple_python_0"), CORRECT) is True


def test_wrong_argument_scores_false():
    assert score(load_task("simple_python_0"), CORRECT.replace("10", "11")) is False


def test_wrong_function_scores_false():
    wrong = CORRECT.replace("calculate_triangle_area", "area")
    assert score(load_task("simple_python_0"), wrong) is False


@pytest.mark.parametrize(
    "text",
    [
        "not a call",
        "",
        "<tool_call>\n{broken json\n</tool_call>",
        '<tool_call>\n{"name": "f"}\n</tool_call>',
        '<tool_call>\n{"name": "f", "arguments": "x"}\n</tool_call>',
    ],
)
def test_unparseable_output_scores_false(text):
    assert parse_tool_calls(text) is None
    assert score(load_task("simple_python_0"), text) is False


def test_prompt_contains_tools_and_question():
    template = (
        "{% for t in tools %}{{ t | tojson }}{% endfor %}"
        "{% for m in messages %}{{ m.content }}{% endfor %}"
        "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
    )
    prompt = build_prompt(load_task("simple_python_0"), template)
    assert '"name": "calculate_triangle_area"' in prompt
    assert "base of 10 units" in prompt
    assert prompt.endswith("<|im_start|>assistant\n")


def test_doubled_braces_in_the_call_format_are_made_single():
    template = '{{ "<tool_call>\\n{{\\"name\\": <function-name>, \\"arguments\\": <args-json-object>}}\\n</tool_call>" }}'
    prompt = build_prompt(load_task("simple_python_0"), template)
    assert prompt == '<tool_call>\n{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call>'


# Failure-type rules, decision A9 (draft).
from ror.bfcl_adapter import failure_types, list_task_ids


def _ft(text, task_id="simple_python_0"):
    return failure_types(load_task(task_id), text)


def test_correct_call_has_no_failure_type():
    assert _ft(CORRECT) == {"missed_call": False, "out_of_list_tool": False, "schema_invalid": False}


def test_no_tool_call_block_is_a_missed_call():
    assert _ft("The area is 25.")["missed_call"] is True


def test_call_to_an_unlisted_function_is_out_of_list():
    r = _ft(CORRECT.replace("calculate_triangle_area", "area"))
    assert r["out_of_list_tool"] is True and r["schema_invalid"] is False


@pytest.mark.parametrize(
    "text",
    [
        "<tool_call>\n{broken json\n</tool_call>",
        '<tool_call>\n{"name": "calculate_triangle_area"}\n</tool_call>',
        '<tool_call>\n{"name": "calculate_triangle_area", "arguments": {"base": 10}}\n</tool_call>',
        CORRECT.replace('"height": 5', '"height": 5, "colour": "red"'),
        CORRECT.replace('"base": 10', '"base": "10"'),
        CORRECT.replace('"base": 10', '"base": true'),
        '<tool_call>\n{"name": "calculate_triangle_area", "arguments": {"base": 10, "hei',
    ],
    ids=["bad-json", "no-arguments", "missing-required", "unknown-arg", "string-for-int",
         "bool-for-int", "unclosed"],
)
def test_schema_invalid_cases(text):
    r = _ft(text)
    assert r["schema_invalid"] is True and r["missed_call"] is False


def test_type_rules():
    from ror.bfcl_adapter import _type_ok
    assert _type_ok(3, "float") and _type_ok(3.5, "float") and not _type_ok("3", "float")
    assert _type_ok(3, "integer") and not _type_ok(3.0, "integer") and not _type_ok(True, "integer")
    assert _type_ok([1, 2], "tuple") and _type_ok({"a": 1}, "dict") and _type_ok(None, "any")


def test_list_task_ids_reads_a_whole_category():
    ids = list_task_ids("multiple")
    assert ids[0] == "multiple_0" and len(ids) == len(set(ids)) == 200
