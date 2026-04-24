# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from http import HTTPStatus
from unittest.mock import AsyncMock

from fastapi import FastAPI
from fastapi.testclient import TestClient

from vllm.entrypoints.serve.runtime_config import api_router


def _make_app(engine_client) -> FastAPI:
    app = FastAPI()
    app.state.engine_client = engine_client
    app.include_router(api_router.router)
    return app


def test_update_runtime_config_route_forwards_payload():
    engine_client = AsyncMock()
    engine_client.update_runtime_config.return_value = {
        "active": {"max_num_seqs": 6},
        "capacities": {"max_num_seqs": 8},
    }
    client = TestClient(_make_app(engine_client))

    response = client.post(
        "/update_runtime_config",
        json={"max_num_seqs": 6, "stream_interval": 2},
    )

    assert response.status_code == HTTPStatus.OK
    assert response.json()["active"]["max_num_seqs"] == 6
    engine_client.update_runtime_config.assert_awaited_once_with(
        {"max_num_seqs": 6, "stream_interval": 2}
    )


def test_update_runtime_config_route_rejects_non_object_payload():
    client = TestClient(_make_app(AsyncMock()))

    response = client.post("/update_runtime_config", json=[1, 2, 3])

    assert response.status_code == HTTPStatus.BAD_REQUEST
    assert "JSON object" in response.json()["detail"]


def test_update_runtime_config_route_handles_not_implemented():
    engine_client = AsyncMock()
    engine_client.update_runtime_config.side_effect = NotImplementedError()
    client = TestClient(_make_app(engine_client))

    response = client.post("/update_runtime_config", json={"max_num_seqs": 6})

    assert response.status_code == HTTPStatus.NOT_IMPLEMENTED
