from fastapi import Depends
from fastapi.testclient import TestClient

from app.api.dependencies import get_evidence_retrieval_service
from app.main import create_app


class FakeRetrievalService:
    def __init__(self):
        self.close_calls = 0

    def close(self):
        self.close_calls += 1


def test_retrieval_service_has_application_lifecycle(monkeypatch):
    created_services = []

    def create_fake_service():
        service = FakeRetrievalService()
        created_services.append(service)
        return service

    monkeypatch.setattr(
        "app.main.EvidenceRetrievalService",
        create_fake_service,
    )

    app = create_app()

    def inspect_service(
        service=Depends(get_evidence_retrieval_service),
    ):
        return {"instance_id": id(service)}

    app.add_api_route(
        "/_test/retrieval-service",
        inspect_service,
        methods=["GET"],
    )

    with TestClient(app) as client:
        assert len(created_services) == 1

        first = client.get("/_test/retrieval-service")
        second = client.get("/_test/retrieval-service")

        assert first.status_code == 200
        assert second.status_code == 200

        assert first.json()["instance_id"] == second.json()["instance_id"]
        assert created_services[0].close_calls == 0

    assert created_services[0].close_calls == 1
