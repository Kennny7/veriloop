"""Shared pytest fixtures using zero-Docker local backends and deterministic hash embeddings."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from veriloop.api.app import AppServices, build_services, create_app
from veriloop.config import Settings, reset_settings_cache
from veriloop.ingestion.nobel_loader import parse_snapshot_to_records

SAMPLE_SNAPSHOT = {
    "source": "test-nobel-snapshot",
    "start_year": 2020,
    "end_year": 2024,
    "prizes": [
        {
            "awardYear": "2024",
            "category": {"en": "Physics"},
            "categoryFullName": {"en": "The Nobel Prize in Physics"},
            "dateAwarded": "2024-10-08",
            "prizeAmountAdjusted": 11000000,
            "laureates": [
                {
                    "id": "1037",
                    "knownName": {"en": "John J. Hopfield"},
                    "fullName": {"en": "John Joseph Hopfield"},
                    "portion": "1/2",
                    "motivation": {
                        "en": "for foundational discoveries and inventions that enable machine learning with artificial neural networks"
                    },
                },
                {
                    "id": "1038",
                    "knownName": {"en": "Geoffrey Hinton"},
                    "fullName": {"en": "Geoffrey Everest Hinton"},
                    "portion": "1/2",
                    "motivation": {
                        "en": "for foundational discoveries and inventions that enable machine learning with artificial neural networks"
                    },
                },
            ],
        },
        {
            "awardYear": "2024",
            "category": {"en": "Chemistry"},
            "categoryFullName": {"en": "The Nobel Prize in Chemistry"},
            "dateAwarded": "2024-10-09",
            "prizeAmountAdjusted": 11000000,
            "laureates": [
                {
                    "id": "1039",
                    "knownName": {"en": "David Baker"},
                    "fullName": {"en": "David Baker"},
                    "portion": "1/2",
                    "motivation": {"en": "for computational protein design"},
                },
                {
                    "id": "1040",
                    "knownName": {"en": "Demis Hassabis"},
                    "fullName": {"en": "Demis Hassabis"},
                    "portion": "1/4",
                    "motivation": {"en": "for protein structure prediction"},
                },
            ],
        },
        {
            "awardYear": "2025",
            "category": {"en": "Physics"},
            "categoryFullName": {"en": "The Nobel Prize in Physics"},
            "dateAwarded": "2025-10-07",
            "prizeAmountAdjusted": 11000000,
            "laureates": [
                {
                    "id": "1050",
                    "knownName": {"en": "John Clarke"},
                    "fullName": {"en": "John Clarke"},
                    "portion": "1/3",
                    "motivation": {
                        "en": "for the discovery of macroscopic quantum mechanical tunnelling and energy quantisation in an electric circuit"
                    },
                }
            ],
        },
    ],
    "laureate_details": {
        "1037": {
            "gender": "male",
            "birth": {"date": "1933-07-15", "place": {"city": {"en": "Chicago"}, "country": {"en": "USA"}}},
            "wikipedia": {"english": "https://en.wikipedia.org/wiki/John_Hopfield"},
        },
        "1038": {
            "gender": "male",
            "birth": {"date": "1947-12-06", "place": {"city": {"en": "London"}, "country": {"en": "United Kingdom"}}},
            "wikipedia": {"english": "https://en.wikipedia.org/wiki/Geoffrey_Hinton"},
        },
        "1039": {
            "gender": "male",
            "birth": {"date": "1962-10-06", "place": {"city": {"en": "Seattle"}, "country": {"en": "USA"}}},
            "wikipedia": {"english": "https://en.wikipedia.org/wiki/David_Baker"},
        },
        "1040": {
            "gender": "male",
            "birth": {"date": "1976-07-27", "place": {"city": {"en": "London"}, "country": {"en": "United Kingdom"}}},
            "wikipedia": {"english": "https://en.wikipedia.org/wiki/Demis_Hassabis"},
        },
        "1050": {
            "gender": "male",
            "birth": {"date": "1942-02-10", "place": {"city": {"en": "Cambridge"}, "country": {"en": "United Kingdom"}}},
            "wikipedia": {"english": "https://en.wikipedia.org/wiki/John_Clarke_(physicist)"},
        },
    },
    "wiki_summaries": {
        "1037": "John Joseph Hopfield is an American physicist known for associative neural networks and won the 2024 Nobel Prize in Physics.",
        "1040": "Demis Hassabis is a British AI researcher who co-developed AlphaFold for protein structure prediction.",
    },
}


@pytest.fixture()
def test_settings(tmp_path: Path) -> Settings:
    reset_settings_cache()
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        veriloop_env="test",
        veriloop_backend_mode="local",
        llm_base_url="http://127.0.0.1:9/v1",  # Guaranteed offline for fast deterministic tests
        llm_fallback_base_url="",
        llm_timeout=0.5,
        embedding_provider="hash",
        embedding_dim=128,
        ml_models_enabled=False,
        sqlite_fallback_path=str(tmp_path / "test_veriloop.db"),
        local_object_dir=str(tmp_path / "objects"),
        log_file_path=str(tmp_path / "logs" / "test.jsonl"),
        seed_data_dir=str(tmp_path / "seed"),
        logstash_http_url="",
        langfuse_enabled=False,
    )


@pytest.fixture()
def test_services(test_settings: Settings) -> AppServices:
    services = build_services(test_settings, auto_seed=False)
    laureates, prizes, awards, docs = parse_snapshot_to_records(SAMPLE_SNAPSHOT)
    services.sql_store.replace_nobel_data(laureates, prizes, awards)
    services.sql_store.upsert_documents(docs)
    services.bm25_index.set_documents(docs)
    services.vector_store.upsert_documents(docs)
    return services


@pytest.fixture()
def api_client(test_settings: Settings, test_services: AppServices) -> TestClient:
    app = create_app(settings=test_settings, services=test_services, auto_seed=False)
    with TestClient(app) as client:
        yield client
