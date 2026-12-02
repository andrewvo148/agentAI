import inspect
import json
import os
import sys
from openai import OpenAI

BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:11434/v1")
CHAT_MODEL = os.getenv("CHAT_MODEL", "llama3.2:3b")

client = OpenAI(base_url=BASE_URL, api_key=os.getenv("OPENAI_API_KEY", "local"))


def add_numbers(a, b):
    """
    Tool for adding two numbers together.

    This tool takes two numbers as input and returns their sum. It can be
    used for:
    - Basic addition operations
    - Combining numeric values
    - First step in more complex calculations

    Args:
        a (float): The first number to add
        b (float): The second number to add

    Returns:
        float: The sum of the two input numbers (a + b)

    Example:
        add_numbers(5.0, 3.0) -> 8.0
        add_numbers(-1.0, 1.0) -> 0.0
    """
    return a + b


def multiply_numbers(a, b):
    """
    Tool for multiplying two numbers together.

    Args:
        a (float): The first number to multiply
        b (float): The second number to multiply

    Returns:
        float: The product of the two input numbers (a * b)
    """
    return a * b


# Only functions listed here can be called by the model.
TOOLS = {"add_numbers": add_numbers, "multiply_numbers": multiply_numbers}


def number_tool_schema(fn):
    """JSON description of a two-number tool; the model only ever sees this, never the code."""
    return {
        "type": "function",
        "function": {
            "name": fn.__name__,
            "description": inspect.getdoc(fn),
            "parameters": {
                "type": "object",
                "properties": {"a": {"type": "number"}, "b": {"type": "number"}},
                "required": ["a", "b"],
            },
        },
    }


TOOL_SCHEMAS = [number_tool_schema(fn) for fn in TOOLS.values()]


def call_tool(call):
    """Run one tool call; errors go back to the model as text so it can retry."""
    fn = TOOLS.get(call.function.name)
    if fn is None:
        return f"Error: unknown tool '{call.function.name}'"
    try:
        args = json.loads(call.function.arguments)
        result = fn(**args)
    except Exception as e:
        return f"Error: {type(e).__name__}: {e}"
    print(f"  [tool] {call.function.name}({args}) -> {result}")
    return json.dumps(result)


def run(question, max_steps=5):
    messages = [{"role": "user", "content": question}]
    for _ in range(max_steps):
        msg = client.chat.completions.create(
            model=CHAT_MODEL, messages=messages, tools=TOOL_SCHEMAS
        ).choices[0].message
        if not msg.tool_calls:
            return msg.content
        messages.append(msg)
        for call in msg.tool_calls:
            messages.append({"role": "tool", "tool_call_id": call.id, "content": call_tool(call)})
    return "Stopped: too many tool calls."


if __name__ == "__main__":
    print(run(" ".join(sys.argv[1:]) or "What is the result of (6.7 + 3.3) * 2.0?"))
