#!/usr/bin/env python3
"""Validation tests run against a deployed model: chat, token usage, streaming
usage, tool calling and structured output. Exits non-zero on any failure."""
import argparse
import json
import sys

from openai import OpenAI

WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}

PERSON_SCHEMA = {
    "type": "object",
    "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
    "required": ["name", "age"],
    "additionalProperties": False,
}


def test_chat_and_usage(client, model):
    r = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": "Say hello in one short sentence."}],
        max_tokens=32,
    )
    assert r.choices[0].message.content, "empty completion"
    u = r.usage
    assert u and u.prompt_tokens > 0 and u.completion_tokens > 0, "usage missing or zero"
    assert u.total_tokens == u.prompt_tokens + u.completion_tokens, "usage totals inconsistent"


def test_streaming_usage(client, model):
    stream = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": "Count from 1 to 5."}],
        max_tokens=32,
        stream=True,
        stream_options={"include_usage": True},
    )
    usage = None
    text = ""
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            text += chunk.choices[0].delta.content
        if chunk.usage:
            usage = chunk.usage
    assert text, "no streamed content"
    assert usage and usage.completion_tokens > 0, "no usage in final stream chunk"


def test_tool_calling(client, model):
    r = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": "What's the weather in Paris right now?"}],
        tools=[WEATHER_TOOL],
        tool_choice="auto",
        max_tokens=128,
    )
    calls = r.choices[0].message.tool_calls
    assert calls, "model returned no tool call"
    assert calls[0].function.name == "get_weather", f"wrong tool: {calls[0].function.name}"
    args = json.loads(calls[0].function.arguments)
    assert "city" in args, f"missing 'city' in arguments: {args}"


def test_structured_output(client, model):
    r = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": "Invent a person. Respond as JSON."}],
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "person", "schema": PERSON_SCHEMA, "strict": True},
        },
        max_tokens=64,
    )
    obj = json.loads(r.choices[0].message.content)
    assert isinstance(obj.get("name"), str) and isinstance(obj.get("age"), int), f"bad JSON: {obj}"


TESTS = [test_chat_and_usage, test_streaming_usage, test_tool_calling, test_structured_output]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", default="http://localhost:8000/v1")
    p.add_argument("--model", default="chat-model")
    args = p.parse_args()

    client = OpenAI(base_url=args.base_url, api_key="not-needed")
    failed = 0
    for t in TESTS:
        try:
            t(client, args.model)
            print(f"PASS {t.__name__}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {t.__name__}: {e}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
