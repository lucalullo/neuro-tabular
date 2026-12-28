from importlib.metadata import version

import neurotabular


def test_version():
    assert neurotabular.__version__ == version("neurotabular")
