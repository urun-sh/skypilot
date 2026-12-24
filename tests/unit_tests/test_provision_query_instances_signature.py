"""Every cloud's query_instances accepts what the status refresh passes.

A cloud that lacks a keyword raises TypeError only after it has created, and
started billing for, the machine.
"""
import ast
import inspect
import pathlib

import pytest

from sky import provision

_PROVISION_DIR = pathlib.Path(provision.__file__).parent
_IMPLS = sorted(path for path in _PROVISION_DIR.glob('*/instance.py')
                if '\ndef query_instances(' in path.read_text(encoding='utf-8'))


@pytest.mark.parametrize('path', _IMPLS, ids=lambda p: p.parent.name)
def test_query_instances_accepts_the_routed_arguments(path):
    routed = set(inspect.signature(provision.query_instances).parameters)
    tree = ast.parse(path.read_text(encoding='utf-8'))
    (impl,) = (
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == 'query_instances')
    accepted = {arg.arg for arg in impl.args.args + impl.args.kwonlyargs}
    if impl.args.kwarg is None:
        assert routed - {'provider_name'} <= accepted
