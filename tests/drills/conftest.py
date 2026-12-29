import pytest
from rig import Bench

from sendit.adapters.agent.link import CommandLinks


@pytest.fixture(params=[4, 6], ids=["cpu-limited", "all-gpus"])
def gpu_host_cpus(request, monkeypatch):
    """Model both CPU budgets on the six-GPU hosts, independent of the CI runner."""
    cpus = request.param
    open_link = CommandLinks.open

    def connect(self, node, *, epoch, since):
        link = open_link(self, node, epoch=epoch, since=since)
        hardware = link.hello.hardware.model_copy(update={"cpus": cpus})
        link.hello = link.hello.model_copy(update={"hardware": hardware})
        return link

    monkeypatch.setattr(CommandLinks, "open", connect)
    return cpus


@pytest.fixture
def bench(project):
    made = []

    def build(**options):
        made.append(Bench(project, **options))
        return made[-1]

    yield build
    for item in made:
        item.close()
