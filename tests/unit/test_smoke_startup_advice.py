"""A single measured preparation time cannot predict savings per pod."""

from sendit.adapters.cli.smoke import advice


def summarize(runtime):
    status = dict(
        run="demo",
        outcome="done",
        machines=[dict(runtime=runtime, boot_seconds=21.0, prepare_seconds=86.0, hourly_usd=2.19)],
        job_list=[],
    )
    return " ".join(advice(status)["advice"])


def test_mounted_volume_miss_is_not_a_recommendation_to_attach_one():
    tip = summarize({"source": "installed", "volume_miss": True})
    assert "volume misses 1" in tip and "image bake" not in tip


def test_cached_reports_source():
    tip = summarize({"source": "cached"})
    assert "cached 1" in tip and "warmup" in tip


def test_legacy_runtime_makes_no_speed_promise():
    tip = summarize(None)
    assert "reached 86s" in tip and "image bake" in tip
    assert "~1m" not in tip and "on every pod" not in tip
