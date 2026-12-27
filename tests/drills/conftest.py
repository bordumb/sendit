import pytest
from rig import Bench


@pytest.fixture
def bench(project):
    made = []

    def build(**options):
        made.append(Bench(project, **options))
        return made[-1]

    yield build
    for item in made:
        item.close()
