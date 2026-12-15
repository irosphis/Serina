"""Qwen4 text tool protocol for the native GSQ worker. No client code is run here."""

import json
import re
import secrets

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError, ValidationError
from referencing import Registry
from referencing.exceptions import Unresolvable

OPEN = "<tool_call>"
CLOSE = "</tool_call>"
NAME = re.compile(r"[\w.:-]{1,128}")
INSTRUCTIONS = """# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
"""
FORMAT = """</tools>

If you choose to call a function, use exactly this format:
<tool_call>
<function={function-name}>
<parameter={parameter-name}>
{parameter-value}
</parameter>
</function>
</tool_call>"""


def dumps(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def name_of(fn):
    name = fn.get("name") if isinstance(fn, dict) else None
    if not isinstance(name, str) or not NAME.fullmatch(name):
        raise ValueError("Invalid function name")
    return name


def arguments(value):
    if isinstance(value, str):
        value = json.loads(value or "{}")
    if not isinstance(value, dict) or any(not NAME.fullmatch(k) for k in value):
        raise ValueError("Expected an object of named arguments")
    return value


def history_call(call):
    if not isinstance(call, dict) or call.get("type", "function") != "function":
        raise ValueError("Expected a function call")
    fn = call.get("function")
    name = name_of(fn)
    parts = [f"{OPEN}\n<function={name}>\n"]
    for key, value in arguments(fn.get("arguments", {})).items():
        text = value if isinstance(value, str) else dumps(value)
        # Keep user-controlled data within the argument's delimiters.
        text = text.replace("</parameter>", "&lt;/parameter&gt;")
        parts.append(f"<parameter={key}>\n{text}\n</parameter>\n")
    return "".join(parts) + "</function>\n" + CLOSE


def history(messages):
    """Match parallel results by ID and restore declaration order for Qwen4."""
    pending = []
    results = {}
    for msg in messages:
        role = msg.get("role")
        if role == "developer":
            role = "system"
        content = msg.get("content")
        if isinstance(content, list):
            content = "".join(item["text"] for item in content)
        calls = msg.get("tool_calls") or []
        if calls and (role != "assistant" or not isinstance(calls, list)):
            raise ValueError("tool_calls must be an assistant array")
        if content is None and calls:
            content = ""
        if role not in ("assistant", "system", "user", "tool") or not isinstance(content, str):
            raise ValueError("Native backend expects text messages")
        if role == "tool":
            cid = msg.get("tool_call_id")
            if not isinstance(cid, str) or cid not in pending or cid in results:
                raise ValueError("Unmatched or duplicate tool_call_id")
            results[cid] = content
            if len(results) == len(pending):
                for key in pending:
                    yield "tool", results[key] + "\n"
                pending.clear()
                results.clear()
            continue
        if pending:
            raise ValueError("Missing tool result")
        if role == "assistant":
            content = "<think></think>" + content.strip()
            for call in calls:
                content += history_call(call)
                cid = call.get("id")
                if not isinstance(cid, str) or not cid or cid in pending:
                    raise ValueError("Expected unique tool call IDs")
                pending.append(cid)
        yield role, content
    if pending:
        raise ValueError("Missing tool result")


class Tools:
    def __init__(self, params):
        specs = params.get("tools", [])
        if not isinstance(specs, list) or len(specs) > 128:
            raise ValueError("Expected an array of up to 128 functions")
        self.functions = {}
        for spec in specs:
            if not isinstance(spec, dict) or spec.get("type") != "function":
                raise ValueError("Expected OpenAI function tools")
            fn = spec.get("function")
            name = name_of(fn)
            schema = fn.get("parameters", {})
            if name in self.functions or not isinstance(schema, dict) or schema.get("type", "object") != "object":
                raise ValueError("Duplicate function or invalid parameters")
            try:
                Draft202012Validator.check_schema(schema)
            except SchemaError as exc:
                raise ValueError(f"Invalid parameter schema for {name}") from exc
            self.functions[name] = fn
        self.parallel = params.get("parallel_tool_calls", True)
        if type(self.parallel) is not bool:
            raise ValueError("parallel_tool_calls must be boolean")
        choice = params.get("tool_choice", "auto")
        if isinstance(choice, dict) and choice.get("type") == "function":
            name = name_of(choice.get("function"))
            if name not in self.functions:
                raise ValueError("Requested function was not declared")
            self.functions = {name: self.functions[name]}
            choice = "required"
        if choice not in ("none", "auto", "required"):
            raise ValueError("Unsupported tool_choice")
        if choice == "none":
            self.functions.clear()
        self.required = choice == "required"
        if self.required and not self.functions:
            raise ValueError("tool_choice requires at least one function")
        self.prefix = ""
        if self.required and params["reasoning_effort"] == "none":
            self.prefix = OPEN + "\n"
            if len(self.functions) == 1:
                self.prefix += f"<function={next(iter(self.functions))}>\n"

    def instructions(self):
        if not self.functions:
            return ""
        lines = "".join(dumps(dict(type="function", function=fn)) + "\n" for fn in self.functions.values())
        if "<|im_" in lines or "</tools>" in lines:
            raise ValueError("Reserved delimiter in tool schema")
        text = "\n\n" + INSTRUCTIONS + lines + FORMAT
        if self.required:
            text += "\nYou must call a listed function in your next response."
        if not self.parallel:
            text += "\nMake at most one function call."
        return text

    def parse(self, body):
        body = body.strip()
        if body.startswith("{"):
            fn = json.loads(body)
            name = name_of(fn)
            args = arguments(fn.get("arguments", {}))
        else:
            header = re.match(r"<function=([\w.:-]+)>", body)
            if not header or not body.endswith("</function>"):
                raise ValueError("Malformed Qwen function")
            name = header[1]
            props = self.functions.get(name, {}).get("parameters", {}).get("properties", {})
            args = {}
            data = body[header.end():-len("</function>")].strip()
            while data:
                param = re.match(r"<parameter=([\w.:-]+)>\n?", data)
                if not param or param[1] in args:
                    raise ValueError("Malformed function parameter")
                key = param[1]
                raw, sep, data = data[param.end():].partition("</parameter>")
                if not sep:
                    raise ValueError("Missing parameter closing tag")
                data = data.strip()
                raw = raw.removesuffix("\n")
                schema = props.get(key, {})
                value = raw
                if not isinstance(schema, dict) or schema.get("type") != "string":
                    try:
                        value = json.loads(raw)
                    except ValueError:
                        pass
                args[key] = value
        if name not in self.functions:
            raise ValueError("Undeclared tool")
        schema = self.functions[name].get("parameters", {})
        # Client schemas never authorize network access, including remote refs.
        try:
            Draft202012Validator(schema, registry=Registry()).validate(args)
        except (ValidationError, Unresolvable, RecursionError) as exc:
            raise ValueError("Generated arguments do not match the tool schema") from exc
        return dict(id="call_" + secrets.token_hex(12), type="function",
                    function=dict(name=name, arguments=dumps(args)))


class ToolOutput:
    """Stream ordinary text immediately. Only publish complete, validated calls."""

    def __init__(self, tools):
        self.tools = tools
        self.buffer = tools.prefix
        self.in_call = bool(self.buffer)
        self.chunks = []

    def feed(self, text):
        if not self.tools.functions or not text:
            return text
        if self.in_call:
            self.chunks.append(text)
            return ""
        data = self.buffer + text
        start = data.find(OPEN)
        if start >= 0:
            self.buffer = data[start:]
            self.in_call = True
            return data[:start]
        start = data.rfind("<")
        if start >= 0 and OPEN.startswith(data[start:]):
            self.buffer = data[start:]
            return data[:start]
        self.buffer = ""
        return data

    def finish(self, reason):
        if not self.in_call:
            if self.tools.required and reason != "length":
                raise ValueError("Required tool call missing")
            return self.buffer, []
        if reason == "length":
            return "", []
        data = self.buffer + "".join(self.chunks)
        calls = []
        # Do not dispatch even a valid first call if the rest is truncated.
        while data:
            body, end, rest = data.partition(CLOSE)
            if not end or not body.startswith(OPEN):
                raise ValueError("Invalid tool call block")
            calls.append(self.tools.parse(body[len(OPEN):]))
            data = rest.lstrip()
        if not self.tools.parallel and len(calls) > 1:
            raise ValueError("Multiple calls disabled")
        return "", calls
