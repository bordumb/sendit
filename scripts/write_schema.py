"""Write the agent message format as JSON Schema for programs in other languages."""

import json
from pathlib import Path

from pydantic.json_schema import models_json_schema

from sendit.domain.wire import PROTOCOL, AgentEvent, AgentHello, JobOrder, Preparation

TARGET = Path(__file__).parent.parent / "agent/protocol.schema.json"


def build() -> str:
    """Return the schema text."""
    models = [(m, "validation") for m in (JobOrder, Preparation, AgentHello, AgentEvent)]
    _, schema = models_json_schema(models, title="sendit agent messages")
    schema["$comment"] = f"protocol {PROTOCOL}. Written by scripts/write_schema.py"
    return json.dumps(schema, indent=2, sort_keys=True) + "\n"


if __name__ == "__main__":
    TARGET.write_text(build())
