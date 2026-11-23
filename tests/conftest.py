"""pytest setup for tests/test_composite_mbf.py.

That file is also a script (python tests/test_composite_mbf.py ORIGINAL [SNAPSHOT [PREVIOUS [BASE]]]): each of its
checks takes the composite module(s) and returns its number of failures. Here the fixtures provide the modules and
pytest_pyfunc_call() fails a check that returns failures:
    new: src/MotifCompendium/analysis/annotation.py (MotifCompendium.analysis.annotation, whose Bellman-Ford section
        was utils/composite.py), pinned to ic_scale=False except in test_ic_scale (as the script runs it);
    orig, snap, prev, base: the reference composite.py files of the script's arguments, from the environment
        variables MBF_ORIGINAL_COMPOSITE, MBF_SNAPSHOT_COMPOSITE, MBF_PREVIOUS_COMPOSITE and MBF_BASE_COMPOSITE
        (next_version commits 4886214, 4af9021, 5c9d388 and b831a8d); a check whose reference is not given is
        skipped.
"""

import os

import pytest

_ANNOTATION = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "MotifCompendium", "analysis",
                          "annotation.py")
_REFERENCES = {"orig": "MBF_ORIGINAL_COMPOSITE", "snap": "MBF_SNAPSHOT_COMPOSITE",
               "prev": "MBF_PREVIOUS_COMPOSITE", "base": "MBF_BASE_COMPOSITE"}


def _is_mbf(node):
    return node.module.__name__.rsplit(".", 1)[-1] == "test_composite_mbf"


@pytest.fixture(scope="module")
def _new_modules(request):
    """annotation.py loaded twice: as is (test_ic_scale) and pinned to ic_scale=False (every other check)."""
    t = request.module
    as_is = t.load_module(_ANNOTATION, "composite_new_ic_scale")
    pinned = t.load_module(_ANNOTATION, "composite_new")
    t.pin_ic_scale_off(pinned)
    return as_is, pinned


@pytest.fixture
def new(request, _new_modules):
    return _new_modules[0] if request.function.__name__ == "test_ic_scale" else _new_modules[1]


def _reference(request, name):
    path = os.environ.get(_REFERENCES[name])
    if not path:
        pytest.skip(f"{_REFERENCES[name]} is not set (the path of a reference composite.py)")
    return request.module.load_module(path, f"composite_{name}")


@pytest.fixture(scope="module")
def orig(request):
    return _reference(request, "orig")


@pytest.fixture(scope="module")
def snap(request):
    return _reference(request, "snap")


@pytest.fixture(scope="module")
def prev(request):
    return _reference(request, "prev")


@pytest.fixture(scope="module")
def base(request):
    return _reference(request, "base")


@pytest.hookimpl(tryfirst=True)
def pytest_pyfunc_call(pyfuncitem):
    """A check of test_composite_mbf.py passes when it returns no failures."""
    if not _is_mbf(pyfuncitem):
        return None
    kwargs = {name: pyfuncitem.funcargs[name] for name in pyfuncitem._fixtureinfo.argnames}
    failures = pyfuncitem.obj(**kwargs)
    assert not failures, f"{pyfuncitem.name}: {failures} failures (see the captured output)"
    return True
