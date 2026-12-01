from unittest.mock import Mock

import pytest

from rag.rag_pipeline import RAGPipeline


@pytest.fixture
def pipeline():

    return RAGPipeline(
        retriever=Mock(),
        generator=Mock(),
        client=Mock(),
    )


def test_client_closed_on_success(pipeline):

    client = pipeline._client

    with pipeline as rag:
        assert rag is pipeline

    client.close.assert_called_once()


def test_client_closed_on_failure(pipeline):

    client = pipeline._client

    with pytest.raises(RuntimeError):

        with pipeline:
            raise RuntimeError("Simulated execution failure")

    client.close.assert_called_once()


def test_repeated_close(pipeline):

    client = pipeline._client

    pipeline.close()
    pipeline.close()

    client.close.assert_called_once()


def test_pipeline_without_client():

    pipeline = RAGPipeline(
        retriever=Mock(),
        generator=Mock(),
    )

    pipeline.close()