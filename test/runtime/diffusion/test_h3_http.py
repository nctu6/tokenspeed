# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""MiniMax-H3 HTTP: a request's task must be one the loaded DiT serves."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from tokenspeed.runtime.diffusion.config import H3Config
from tokenspeed.runtime.diffusion.job import VideoJobQueue
from tokenspeed.runtime.diffusion.pipeline import H3GenerateResult
from tokenspeed.runtime.entrypoints.diffusion_http import create_app


class _Pipeline:
    """The server's config with generation stood in (no model weights)."""

    def __init__(self, workflow: str):
        self.config = H3Config(model_path="/models/h3", workflow=workflow)
        self.requests = []

    def generate(self, request):
        self.requests.append(request)
        return H3GenerateResult(
            mp4_bytes=b"\0\0\0\x18ftypmp42",
            width=request.width,
            height=request.height,
            num_frames=1,
            sampling_rate=48000,
            seed=request.seed,
        )


def _client(workflow):
    pipeline = _Pipeline(workflow)
    queue = VideoJobQueue(pipeline.generate, num_runners=1)
    return pipeline, queue, TestClient(create_app(pipeline, queue, "test"))


def _form(task):
    return {"prompt": "a quiet night", "extra_params": json.dumps({"task": task})}


@pytest.mark.parametrize(
    "workflow,task,served",
    [
        ("ref2va", "t2va", False),
        ("ref2va", "fl2va", False),
        ("ref2va", "bogus", False),
        ("t2va", "ref2va", False),
        ("fl2va", "t2va", True),
        ("t2va", "fl2va", True),
        ("all", "t2va", True),
    ],
)
def test_a_task_the_server_does_not_load_is_a_bad_request(workflow, task, served):
    pipeline, queue, client = _client(workflow)
    try:
        sync = client.post("/v1/videos/sync", data=_form(task))
        submitted = client.post("/v1/videos", data=_form(task))
    finally:
        queue.shutdown()
    if served:
        assert sync.status_code == 200
        assert sync.content.startswith(b"\0\0\0\x18ftyp")
        assert submitted.status_code == 202
    else:
        for response in (sync, submitted):
            assert response.status_code == 400
            assert f"task {task!r} is not served" in response.json()["error"]
        assert pipeline.requests == []
