# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os

import pytest

import bench  # noqa: F401  # before torch loads: one MKL thread in every thread (bench/__init__.py)
from sim_tools_mcp.tools import ToolBox


@pytest.fixture(scope="session", autouse=True)
def _keep_the_result_store_out_of_the_home(tmp_path_factory):
    """The stdio server writes the store to disk. Tests must not fill the real home directory."""
    previous = os.environ.get("SIM_TOOLS_STORE")
    os.environ["SIM_TOOLS_STORE"] = str(tmp_path_factory.mktemp("result-store") / "results.sqlite")
    yield
    if previous is None:
        os.environ.pop("SIM_TOOLS_STORE", None)
    else:
        os.environ["SIM_TOOLS_STORE"] = previous


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture(scope="session")
def toolbox() -> ToolBox:
    return ToolBox.load()
