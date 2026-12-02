import json


def to_obj(s):
    """Parse a JSON string from the LLM; return {} if it isn't valid JSON."""
    try:
        return json.loads(s)
    except Exception:
        return {}
