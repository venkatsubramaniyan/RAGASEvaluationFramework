import asyncio
import io
import json
import logging
import os
import runpy
import socket
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import yaml

from evaluation.evaluator import Evaluator
from evaluation.schemas import GoldenSample
from rag.embedding import EmbeddingService
from rag.generator import ResponseGenerator
from rag.rag_pipeline import RAGPipeline
from rag.retriever import Retriever
from rag.schemas import DocumentChunk
from rag.vector_store import VectorStore
from utils.dataset_loader import load_jsonl
from utils.logger import setup_logging


ROOT = Path(__file__).resolve().parents[1]


class LoggingTests(unittest.TestCase):
    def setUp(self):
        connect = socket.socket.connect

        def offline_connect(sock, address):
            if isinstance(address, tuple) and address[0] in ("127.0.0.1", "::1"):
                return connect(sock, address)
            raise AssertionError("External network disabled")

        network = patch("socket.socket.connect", offline_connect)
        network.start()
        self.addCleanup(network.stop)
        tracking = patch.dict(os.environ, {"RAGAS_DO_NOT_TRACK": "true"})
        tracking.start()
        self.addCleanup(tracking.stop)

        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.console = io.StringIO()
        self.redirect = redirect_stdout(self.console)
        self.redirect.__enter__()
        self.addCleanup(self.redirect.__exit__, None, None, None)

        config = yaml.safe_load(
            (ROOT / "config" / "logging.yaml").read_text(encoding="utf-8")
        )
        self.log_path = Path(self.directory.name) / "framework.log"
        config["handlers"]["file"]["filename"] = str(self.log_path)
        config["handlers"]["file"]["maxBytes"] = 1024
        config["handlers"]["file"]["backupCount"] = 2
        config["root"]["level"] = "DEBUG"
        for handler in config["handlers"].values():
            handler["level"] = "DEBUG"
        config_path = Path(self.directory.name) / "logging.yaml"
        config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
        root = logging.getLogger()
        previous_handlers = root.handlers[:]
        previous_level = root.level
        setup_logging(str(config_path))

        def restore_logging():
            for handler in root.handlers[:]:
                root.removeHandler(handler)
                handler.close()
            root.handlers = previous_handlers
            root.setLevel(previous_level)

        self.addCleanup(restore_logging)

    def test_console_file_and_rotation(self):
        logger = logging.getLogger("rag.test_rotation")
        for _ in range(20):
            logger.info("Rotation test %s", "x" * 100)

        files = list(Path(self.directory.name).glob("framework.log*"))
        self.assertIn("Rotation test", self.console.getvalue())
        self.assertIn("Rotation test", self.log_path.read_text(encoding="utf-8"))
        self.assertEqual(len(files), 3)
        self.assertTrue(all(path.stat().st_size <= 1024 for path in files))

    def test_validation_exception_and_cached_traceback_are_sanitized(self):
        secret = "SYNTHETIC_PRIVATE_INPUT"
        dataset = Path(self.directory.name) / "dataset.jsonl"
        dataset.write_text(
            json.dumps({"user_input": [secret]}) + "\n", encoding="utf-8"
        )
        try:
            load_jsonl(dataset, GoldenSample)
        except ValueError as exc:
            self.assertIn(secret, str(exc))
            self.assertIsNotNone(exc.__cause__)
            record = logging.getLogger("evaluation.test_validation").makeRecord(
                "evaluation.test_validation", logging.ERROR, __file__, 1,
                "Validation failed", (), sys.exc_info(),
            )
            record.exc_text = secret
            logging.getLogger("evaluation.test_validation").handle(record)

        output = self.console.getvalue()
        file_output = self.log_path.read_text(encoding="utf-8")
        self.assertIn("ValueError", output)
        self.assertIn("exception details omitted", output)
        self.assertNotIn(secret, output)
        self.assertIn("ValueError", file_output)
        self.assertIn("exception details omitted", file_output)
        self.assertNotIn(secret, file_output)

    def test_application_namespaces_and_main_reach_both_handlers(self):
        names = (
            "main", "__main__", "evaluation", "evaluation.evaluator",
            "pipelines.run_evaluation", "rag.retriever", "utils.verify_models",
        )
        for index, name in enumerate(names):
            logging.getLogger(name).info("APP_MARKER_%s", index)

        console = self.console.getvalue()
        file_output = self.log_path.read_text(encoding="utf-8")
        for index in range(len(names)):
            self.assertIn(f"APP_MARKER_{index}", console)
            self.assertIn(f"APP_MARKER_{index}", file_output)

    def test_external_messages_and_exceptions_are_suppressed(self):
        names = ("thirdparty", "openai", "ragas", "ragged", "__main__.other")
        secrets = (
            "SYNTHETIC_API_KEY", "SYNTHETIC_CREDENTIAL",
            "SYNTHETIC_PRIVATE_PAYLOAD",
        )
        logging.getLogger("rag.retriever").info("APPLICATION_VISIBLE")
        for name in names:
            logger = logging.getLogger(name)
            self.addCleanup(logger.setLevel, logger.level)
            logger.setLevel(logging.DEBUG)
            for level in (
                logging.DEBUG, logging.INFO, logging.WARNING,
                logging.ERROR, logging.CRITICAL,
            ):
                logger.log(level, "EXTERNAL_MESSAGE %s", " ".join(secrets))
            try:
                raise ValueError("SYNTHETIC_EXCEPTION_SECRET")
            except ValueError:
                logger.exception("EXTERNAL_EXCEPTION %s", secrets[0])

        for output in (self.console.getvalue(), self.log_path.read_text(encoding="utf-8")):
            self.assertIn("APPLICATION_VISIBLE", output)
            for text in (*secrets, "SYNTHETIC_EXCEPTION_SECRET", "EXTERNAL_MESSAGE",
                         "EXTERNAL_EXCEPTION", "Traceback"):
                self.assertNotIn(text, output)

    def test_handler_levels_remain_independently_configurable(self):
        root = logging.getLogger()
        console = next(
            handler for handler in root.handlers
            if not isinstance(handler, logging.FileHandler)
        )
        file_handler = next(
            handler for handler in root.handlers
            if isinstance(handler, logging.FileHandler)
        )
        console.setLevel(logging.WARNING)
        file_handler.setLevel(logging.ERROR)
        logger = logging.getLogger("rag.test_levels")
        logger.info("INFO_MARKER")
        logger.warning("WARNING_MARKER")
        logger.error("ERROR_MARKER")

        console_output = self.console.getvalue()
        file_output = self.log_path.read_text(encoding="utf-8")
        self.assertNotIn("INFO_MARKER", console_output)
        self.assertIn("WARNING_MARKER", console_output)
        self.assertIn("ERROR_MARKER", console_output)
        self.assertNotIn("INFO_MARKER", file_output)
        self.assertNotIn("WARNING_MARKER", file_output)
        self.assertIn("ERROR_MARKER", file_output)

    def test_cli_failure_is_nonzero_and_does_not_repeat_traceback(self):
        secret = "SYNTHETIC_API_KEY"
        modules = (
            "evaluation.validate_dataset",
            "pipelines.generate_evaluation_dataset",
            "pipelines.ingest_documents",
            "pipelines.run_evaluation",
            "utils.verify_models",
        )
        for module in modules:
            with self.subTest(module=module):
                self.console.seek(0)
                self.console.truncate()
                with patch("utils.logger.setup_logging"), patch(
                    "utils.config_loader.load_config",
                    side_effect=ValueError(secret),
                ), patch("dotenv.load_dotenv"), patch.object(sys, "argv", [module]):
                    with self.assertRaises(SystemExit) as result:
                        runpy.run_module(module, run_name="__main__")

                self.assertEqual(result.exception.code, 1)
                output = self.console.getvalue()
                self.assertEqual(output.count("Traceback"), 1)
                self.assertNotIn(secret, output)

    def test_rag_components_log_counts_without_content(self):
        question = "SYNTHETIC_PRIVATE_PROMPT"
        context = "SYNTHETIC_PRIVATE_CONTEXT"
        response = "SYNTHETIC_PRIVATE_RESPONSE"
        client = Mock()
        client.embeddings.create.return_value.data = [
            SimpleNamespace(index=0, embedding=[0.1])
        ]
        client.responses.create.return_value.output_text = response
        embedding = EmbeddingService(client, "model", 1)
        store = VectorStore.__new__(VectorStore)
        store.collection = Mock()
        store.collection.count.return_value = 1
        store.collection.query.return_value = {
            "documents": [[context]], "ids": [["chunk"]]
        }
        chunk = DocumentChunk(
            chunk_id="chunk", document="doc", page_number=1, text=context
        )
        store.upsert_chunks([chunk], [[0.1]])
        pipeline = RAGPipeline(
            Retriever(embedding, store, 1),
            ResponseGenerator(client, "model", 10, "instructions"),
        )

        result = pipeline.answer(question)
        self.assertEqual(result.response, response)
        self.assertEqual(result.retrieved_contexts, [context])
        output = self.console.getvalue()
        for content in (question, context, response):
            self.assertNotIn(content, output)
            self.assertNotIn(content, self.log_path.read_text(encoding="utf-8"))
        self.assertIn("Vector search completed", output)
        self.assertIn("Response generation completed", output)

    def test_metric_failure_propagates_without_logging_exception_text(self):
        secret = "SYNTHETIC_METRIC_INPUT"

        class FailingMetric:
            async def ascore(self, **kwargs):
                raise ValueError(secret)

        sample = SimpleNamespace(
            user_input=secret, reference=secret, retrieved_contexts=[secret],
            response=secret, test_id="test",
        )
        config = SimpleNamespace(max_concurrent_metric_tasks=1, metric_concurrency=1)
        evaluator = Evaluator({"faithfulness": FailingMetric()}, config)
        with self.assertRaises(ExceptionGroup) as result:
            asyncio.run(evaluator.evaluate_sample(sample))
        self.assertIsInstance(result.exception.exceptions[0], ValueError)
        self.assertIn("Metric faithfulness failed: ValueError", self.console.getvalue())
        self.assertNotIn(secret, self.console.getvalue())
