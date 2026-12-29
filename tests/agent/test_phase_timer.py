"""Time nested work across the real Python-to-agent boundary."""

import json

import pytest

from agent import test_agent
from sendit.application.timing import details


@pytest.mark.parametrize("crash", [False, True])
def test_real_agent_timers(monkeypatch, tmp_path, crash):
    monkeypatch.setattr(
        test_agent,
        "CODE",
        """
import time
def run(ctx):
    with ctx["phase"]("training",items=7):
        time.sleep(.005)
        with ctx["phase"]("evaluation",bytes=21):
            time.sleep(.005)
            if ctx["params"]["crash"]:
                raise RuntimeError("bad fit")
    return {"private":0.98765}
""",
    )
    rig = test_agent.Rig(tmp_path)
    try:
        rig.run("timer", params={"crash": crash})
        event = rig.until("failed" if crash else "finished")
        usage = event.data["usage"]
        _, info = details(usage, usage["seconds"])
        assert "private" not in json.dumps(info)
        traces = info["intervals"]
        assert len(traces) >= 2 and traces[0]["parent"] == traces[1]["id"]
        assert traces[0]["bytes"] == 21 and traces[1]["items"] == 7
        assert traces[0]["ok"] is not crash
        assert info["work_seconds"]["training"] >= info["work_seconds"]["evaluation"] > 0
        assert not info["incomplete"]
    finally:
        rig.stop()
