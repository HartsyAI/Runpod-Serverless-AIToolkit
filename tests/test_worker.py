import base64
import contextlib
import hashlib
import io
import json
import os
import sqlite3
import stat
import sys
import tempfile
import textwrap
import time
import unittest
import zipfile
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import worker


TOKEN = "worker-token-0123456789"


def safetensors(payload: bytes) -> bytes:
    """A real .safetensors file holding one tensor: the header's length, the header, then the bytes it describes."""
    header = json.dumps({"weight": {"dtype": "U8", "shape": [len(payload)], "data_offsets": [0, len(payload)]}}).encode()
    return len(header).to_bytes(8, "little") + header + payload
UPLOAD_TOKEN = "upload-token-abcdefghij"
ORIGINS = {"callback": {"https://hartsy.example"}, "upload": {"https://storage.example"}, "dataset": {"https://storage.example"}}


class Reply:
    """A stand-in for a requests response."""

    def __init__(self, status=200, body=None, headers=None):
        self.status_code = status
        self.headers = headers or {}
        self._body = body
        self.content = b"" if body is None else json.dumps(body).encode()
        self.text = self.content.decode()

    def json(self):
        return self._body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise worker.requests.HTTPError(f"{self.status_code}")

    def close(self):
        pass


class FakeHartsy:
    """Hartsy's side of the worker callbacks, in memory."""

    def __init__(self, job):
        self.job = job
        self.calls = []
        self.down = False
        self.cancel = False
        self.cancel_after_progress = None
        self.refuse_final = False
        self.seen_urls = []
        self.seen_headers = []

    def request(self, method, url, headers=None, data=None, timeout=None, allow_redirects=None):
        self.seen_urls.append(url)
        self.seen_headers.append(dict(headers or {}))
        if self.down:
            raise worker.requests.ConnectionError("down")
        name = url.rsplit("/", 1)[1]
        payload = json.loads(data) if data else None
        self.calls.append((name, payload))
        if name == "job":
            return Reply(200, self.job)
        if name == "progress":
            count = sum(1 for call in self.calls if call[0] == "progress")
            cancel = self.cancel or (self.cancel_after_progress is not None and count >= self.cancel_after_progress)
            return Reply(200, {"cancel": cancel})
        if name == "file":
            if payload["fileName"] != payload["path"].rsplit("/", 1)[1]:
                return Reply(422, {"error": "The file path is not allowed"})
            identifier = hashlib.sha1(payload["path"].encode()).hexdigest()[:12]
            return Reply(200, {"artifactId": identifier, "uploadId": identifier, "uploadToken": UPLOAD_TOKEN, "tusEndpoint": "https://storage.example/api/tus/uploads", "mediaType": "TrainingArtifact", "alreadyStored": False})
        if name in {"complete", "failed"} and self.refuse_final:
            return Reply(409, {"error": "already final"})
        return Reply(200, {})

    def names(self):
        return [name for name, _ in self.calls]

    def last(self, name):
        return next(payload for call, payload in reversed(self.calls) if call == name)


class FakeStorage:
    """A TUS server in memory. It can go down, drop a chunk part-way, or expire tokens."""

    def __init__(self):
        self.uploads = {}
        self.metadata = {}
        self.down = False
        self.fail_patches = 0
        self.reject_tokens = 0
        self.max_chunk = None

    def post(self, url, headers=None, timeout=None, allow_redirects=None):
        if self.down:
            raise worker.requests.ConnectionError("down")
        if self.reject_tokens > 0:
            self.reject_tokens -= 1
            return Reply(401, {"error": "Invalid upload token"})
        fields = {key: base64.b64decode(value).decode() for key, value in (pair.split(" ") for pair in headers["Upload-Metadata"].split(","))}
        if fields.get("uploadToken") != UPLOAD_TOKEN or not fields.get("uploadId"):
            return Reply(401, {"error": "bad token"})
        identifier = fields["uploadId"]
        self.uploads[identifier] = bytearray()
        self.metadata[identifier] = fields | {"length": int(headers["Upload-Length"])}
        return Reply(201, None, {"Location": f"/api/tus/uploads/{identifier}"})

    def head(self, url, headers=None, timeout=None, allow_redirects=None):
        if self.down:
            raise worker.requests.ConnectionError("down")
        identifier = url.rsplit("/", 1)[1]
        if identifier not in self.uploads:
            return Reply(404)
        return Reply(200, None, {"Upload-Offset": str(len(self.uploads[identifier]))})

    def patch(self, url, data=None, headers=None, timeout=None, allow_redirects=None):
        if self.down:
            raise worker.requests.ConnectionError("down")
        identifier = url.rsplit("/", 1)[1]
        stored = self.uploads[identifier]
        if int(headers["Upload-Offset"]) != len(stored):
            return Reply(409)
        if self.fail_patches > 0:
            self.fail_patches -= 1
            stored.extend(data[: len(data) // 2])  # half of the chunk arrived before the connection dropped
            raise worker.requests.ConnectionError("dropped")
        stored.extend(data)
        return Reply(204, None, {"Upload-Offset": str(len(stored))})


def loss_database(path, points):
    connection = sqlite3.connect(path)
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS metric_keys (key TEXT PRIMARY KEY, first_seen_step INTEGER, last_seen_step INTEGER);
        CREATE TABLE IF NOT EXISTS metrics (step INTEGER NOT NULL, key TEXT NOT NULL, value_real REAL, value_text TEXT, PRIMARY KEY (step, key));
        INSERT OR IGNORE INTO metric_keys VALUES ('loss', 1, 1);
        """
    )
    connection.executemany("INSERT INTO metrics VALUES (?, 'loss', ?, NULL)", points)
    connection.commit()
    connection.close()


FAKE_TRAINER = textwrap.dedent(
    '''
    """Stands in for AI Toolkit's run.py. What it does is chosen by the config's fake_mode."""
    import json, sqlite3, sys, time
    from pathlib import Path
    import yaml

    def safetensors(payload):
        header = json.dumps({"weight": {"dtype": "U8", "shape": [len(payload)], "data_offsets": [0, len(payload)]}}).encode()
        return len(header).to_bytes(8, "little") + header + payload

    config = yaml.safe_load(Path(sys.argv[1]).read_text(encoding="utf-8"))["config"]
    process = config["process"][0]
    out = Path(process["training_folder"]) / config["name"]
    (out / "samples").mkdir(parents=True, exist_ok=True)
    mode = process.get("fake_mode", "ok")
    name = config["name"]

    def loss(points):
        connection = sqlite3.connect(out / "loss_log.db")
        connection.executescript("CREATE TABLE IF NOT EXISTS metric_keys (key TEXT PRIMARY KEY, first_seen_step INTEGER, last_seen_step INTEGER); CREATE TABLE IF NOT EXISTS metrics (step INTEGER NOT NULL, key TEXT NOT NULL, value_real REAL, value_text TEXT, PRIMARY KEY (step, key)); INSERT OR IGNORE INTO metric_keys VALUES ('loss', 1, 1);")
        connection.executemany("INSERT INTO metrics VALUES (?, 'loss', ?, NULL)", points)
        connection.commit()
        connection.close()

    print("Loading model")
    sys.stderr.write("\\r  0%|          | 0/20 [00:00<?, ?it/s]\\r 50%|#####     | 10/20 [00:01<00:01, 9.5it/s]")
    sys.stderr.flush()
    if mode == "hang":
        time.sleep(120)
    (out / "samples" / "1796017645611__000000000_0.jpg").write_bytes(b"sample zero")
    (out / "samples" / "1796017645999__000000010_1.jpg").write_bytes(b"sample ten")
    loss([(1, 0.9), (10, 0.5)])
    (out / f"{name}_000000010.safetensors").write_bytes(safetensors(b"checkpoint ten" * 100))
    (out / "optimizer.pt").write_bytes(b"optimizer state")
    (out / ".hidden.safetensors").write_bytes(safetensors(b"hidden"))
    if mode == "fail":
        sys.stderr.write("\\r 60%|######    | 12/20 [00:02<00:01, 9.5it/s]\\n")
        sys.stderr.write("Traceback (most recent call last):\\n  File \\"run.py\\", line 1, in <module>\\ntorch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB\\n")
        sys.stderr.write("\\r 60%|######    | 12/20 [00:02<00:01, 9.5it/s]\\n")
        sys.exit(1)
    loss([(20, 0.25)])
    if mode != "no_model":
        (out / f"{name}.safetensors").write_bytes(safetensors(b"final weights" * 200))
    if mode == "cut_short":
        whole = safetensors(b"a save the trainer was killed while writing" * 50)
        (out / f"{name}_000000020.safetensors").write_bytes(whole[: len(whole) // 2])
    print("Saved")
    '''
)


class Sandbox:
    """A temporary pod disk with a fake AI Toolkit, and the worker's roots pointed at it."""

    def __init__(self, case, mode="ok", prompts=("a red fox", "a blue bird")):
        self.temporary = tempfile.TemporaryDirectory()
        case.addCleanup(self.temporary.cleanup)
        root = Path(self.temporary.name).resolve()
        self.work, self.dataset, self.output, self.toolkit = root / "workspace", root / "dataset", root / "workspace" / "output", root / "toolkit"
        for path in (self.work, self.dataset, self.toolkit):
            path.mkdir(parents=True)
        (self.toolkit / "run.py").write_text(FAKE_TRAINER, encoding="utf-8")
        patches = [
            mock.patch.object(worker, "WORK_ROOT", self.work), mock.patch.object(worker, "DATASET_ROOT", self.dataset),
            mock.patch.object(worker, "OUTPUT_ROOT", self.output), mock.patch.object(worker, "TOOLKIT_ROOT", self.toolkit),
            mock.patch.object(worker, "prepare_dataset", lambda job, allowed: None),
            mock.patch.object(worker, "remove_own_pod", lambda: False),
            mock.patch.dict(os.environ, {"AI_TOOLKIT_REVISION": worker.EXPECTED_REVISION, "HF_HOME": str(self.work / "hf-cache"), "RUNPOD_API_KEY": "runpod-key-123456", "HARTSY_WORKER_TOKEN": TOKEN, "HF_TOKEN": "hf-token-123456"}),
        ]
        for patch in patches:
            patch.start()
            case.addCleanup(patch.stop)
        self.job = self.job_payload(mode, list(prompts))
        self.hartsy = FakeHartsy(self.job)
        self.storage = FakeStorage()
        self.downloads = []

    def job_payload(self, mode, prompts):
        config = {"config": {"name": "fox", "process": [{"training_folder": str(self.output), "fake_mode": mode, "train": {"steps": 20}, "sample": {"prompts": prompts}, "datasets": [{"folder_path": str(self.dataset / "images")}]}]}}
        return {
            "contractVersion": 3, "sessionId": "aitk-71", "aiToolkitRevision": worker.EXPECTED_REVISION, "configYaml": worker.yaml.safe_dump(config),
            "datasetUrls": ["https://storage.example/dataset.zip"], "models": [{"repo": "krea/Krea-2-Turbo"}],
            "stall": {"startupSeconds": 60, "stepSeconds": 60, "silenceSeconds": 60}, "uploadGraceSeconds": 20,
        }

    def run(self, **overrides):
        client = worker.HartsyClient("https://hartsy.example", "71", TOKEN, ORIGINS["callback"], session=self.hartsy, pause=lambda _: None)
        uploader = worker.TusUploader(ORIGINS["upload"], session=self.storage, chunk_bytes=1024)
        options = {"sleep": lambda seconds: time.sleep(min(seconds, 0.05)), "download": lambda *arguments: self.downloads.append(arguments), "heartbeat_interval": 0.05}
        options.update(overrides)
        return worker.Run(client, ORIGINS, uploader, **options)


class EndToEndTests(unittest.TestCase):
    def test_a_finished_run_uploads_every_file_then_reports_complete(self):
        """Samples, the save, the model, the config and the log all reach storage before the final report."""
        box = Sandbox(self)
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            outcome = box.run().execute()
        self.assertEqual("completed", outcome)
        names = box.hartsy.names()
        self.assertEqual(1, names.count("job"))
        self.assertIn("progress", names)
        self.assertLess(names.index("job"), names.index("trainer-exited"))
        self.assertLess(names.index("trainer-exited"), names.index("complete"))
        self.assertTrue(all(index < names.index("complete") for index, name in enumerate(names) if name == "file"))
        self.assertTrue(box.hartsy.last("trainer-exited")["ok"])

        final = box.hartsy.last("complete")
        files = {entry["path"]: entry for entry in final["files"]}
        self.assertEqual({"samples/1796017645611__000000000_0.jpg", "samples/1796017645999__000000010_1.jpg", "checkpoints/fox_000000010.safetensors", "model/fox.safetensors", "config/config.yaml", "log/training-log.txt"}, set(files))
        self.assertTrue(all(entry["outcome"] == "uploaded" for entry in files.values()))
        self.assertEqual("weights", files["model/fox.safetensors"]["kind"])
        self.assertEqual("checkpoint", files["checkpoints/fox_000000010.safetensors"]["kind"])
        self.assertEqual(10, files["checkpoints/fox_000000010.safetensors"]["step"])
        self.assertEqual((10, "a blue bird"), (files["samples/1796017645999__000000010_1.jpg"]["step"], files["samples/1796017645999__000000010_1.jpg"]["prompt"]))
        self.assertEqual((0, "a red fox"), (files["samples/1796017645611__000000000_0.jpg"]["step"], files["samples/1796017645611__000000000_0.jpg"]["prompt"]))
        self.assertEqual([[1, 0.9], [10, 0.5], [20, 0.25]], final["lossPoints"])
        self.assertEqual(0.25, final["finalLoss"])

        model = files["model/fox.safetensors"]
        stored = bytes(box.storage.uploads[model["artifactId"]])
        self.assertEqual(safetensors(b"final weights" * 200), stored)
        self.assertEqual(hashlib.sha256(stored).hexdigest(), model["sha256"])
        self.assertEqual(model["sha256"], box.storage.metadata[model["artifactId"]]["hashSha256"])
        self.assertEqual([("krea/Krea-2-Turbo", None, None, "hf-token-123456")], box.downloads)

        log_text = bytes(box.storage.uploads[files["log/training-log.txt"]["artifactId"]]).decode()
        self.assertIn("Loading model", log_text)
        self.assertNotIn("it/s", log_text)

    def test_the_token_travels_only_in_the_header_and_never_reaches_a_log(self):
        """No callback URL carries the token, every call carries it as a bearer, and nothing printed contains it."""
        box = Sandbox(self)
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            box.run().execute()
        self.assertTrue(box.hartsy.seen_urls)
        self.assertTrue(all(TOKEN not in url for url in box.hartsy.seen_urls))
        self.assertTrue(all(headers.get("Authorization") == f"Bearer {TOKEN}" for headers in box.hartsy.seen_headers))
        self.assertTrue(all(url.startswith("https://hartsy.example/api/training/worker/71/") for url in box.hartsy.seen_urls))
        self.assertNotIn(TOKEN, printed.getvalue())
        self.assertNotIn(UPLOAD_TOKEN, printed.getvalue())

    def test_a_failed_trainer_uploads_its_saves_before_it_reports_failed(self):
        """A run that dies keeps its save, samples and log, and reports the real exception and its kind."""
        box = Sandbox(self, mode="fail")
        with contextlib.redirect_stdout(io.StringIO()):
            outcome = box.run().execute()
        self.assertEqual("failed", outcome)
        names = box.hartsy.names()
        self.assertNotIn("complete", names)
        self.assertLess(names.index("trainer-exited"), names.index("failed"))
        self.assertTrue(all(index < names.index("failed") for index, name in enumerate(names) if name == "file"))
        self.assertFalse(box.hartsy.last("trainer-exited")["ok"])
        failed = box.hartsy.last("failed")
        self.assertEqual("out_of_memory", failed["errorClass"])
        self.assertTrue(failed["detail"].startswith("Traceback (most recent call last):"))
        self.assertIn("CUDA out of memory", failed["detail"])
        self.assertNotIn("it/s", failed["detail"])
        files = {entry["path"]: entry for entry in failed["files"]}
        self.assertEqual("uploaded", files["checkpoints/fox_000000010.safetensors"]["outcome"])
        self.assertEqual("uploaded", files["log/training-log.txt"]["outcome"])
        self.assertNotIn("model/fox.safetensors", files)

    def test_a_trainer_that_exits_cleanly_without_a_model_is_a_failure(self):
        """A save is never relabelled as the finished model."""
        box = Sandbox(self, mode="no_model")
        with contextlib.redirect_stdout(io.StringIO()):
            outcome = box.run().execute()
        self.assertEqual("failed", outcome)
        failed = box.hartsy.last("failed")
        self.assertEqual("no_model", failed["errorClass"])
        kinds = {entry["path"]: entry["kind"] for entry in failed["files"]}
        self.assertEqual("checkpoint", kinds["checkpoints/fox_000000010.safetensors"])
        self.assertNotIn("weights", kinds.values())

    def test_the_config_is_sent_under_the_name_in_its_path(self):
        """On the pod the config is named after the session. Hartsy and storage are given the name in the path."""
        box = Sandbox(self)
        with contextlib.redirect_stdout(io.StringIO()):
            box.run().execute()
        files = {entry["path"]: entry for entry in box.hartsy.last("complete")["files"]}
        self.assertEqual("uploaded", files["config/config.yaml"]["outcome"])
        self.assertEqual("config.yaml", box.storage.metadata[files["config/config.yaml"]["artifactId"]]["filename"])
        self.assertEqual("training-log.txt", box.storage.metadata[files["log/training-log.txt"]["artifactId"]]["filename"])

    def test_a_save_cut_short_by_a_killed_trainer_is_not_uploaded(self):
        box = Sandbox(self, mode="cut_short")
        with contextlib.redirect_stdout(io.StringIO()):
            outcome = box.run().execute()
        self.assertEqual("completed", outcome)
        paths = [entry["path"] for entry in box.hartsy.last("complete")["files"]]
        self.assertIn("checkpoints/fox_000000010.safetensors", paths)
        self.assertNotIn("checkpoints/fox_000000020.safetensors", paths)

    def test_a_run_whose_name_ends_in_digits_still_has_a_finished_model(self):
        box = Sandbox(self)
        config = worker.yaml.safe_load(box.job["configYaml"])
        config["config"]["name"] = "style_202612"
        box.job["configYaml"] = worker.yaml.safe_dump(config)
        with contextlib.redirect_stdout(io.StringIO()):
            outcome = box.run().execute()
        self.assertEqual("completed", outcome)
        kinds = {entry["path"]: entry["kind"] for entry in box.hartsy.last("complete")["files"]}
        self.assertEqual("weights", kinds["model/style_202612.safetensors"])
        self.assertEqual("checkpoint", kinds["checkpoints/style_202612_000000010.safetensors"])

    def test_three_refused_heartbeats_stop_a_run_nobody_will_accept(self):
        box = Sandbox(self, mode="hang")
        original = box.hartsy.request
        box.hartsy.request = lambda method, url, **arguments: Reply(404, {}) if url.endswith("/progress") else original(method, url, **arguments)
        started = time.monotonic()
        with contextlib.redirect_stdout(io.StringIO()):
            outcome = box.run().execute()
        self.assertEqual("cancelled", outcome)
        self.assertLess(time.monotonic() - started, 60)

    def test_optimizer_state_and_hidden_files_are_never_uploaded(self):
        box = Sandbox(self)
        with contextlib.redirect_stdout(io.StringIO()):
            box.run().execute()
        paths = [entry["path"] for entry in box.hartsy.last("complete")["files"]]
        self.assertFalse(any("optimizer" in path or "hidden" in path for path in paths))

    def test_a_cancel_reply_stops_the_trainer(self):
        """Hartsy answers a heartbeat with cancel and the trainer is killed long before it would have finished."""
        box = Sandbox(self, mode="hang")
        box.hartsy.cancel_after_progress = 3
        started = time.monotonic()
        with contextlib.redirect_stdout(io.StringIO()):
            outcome = box.run().execute()
        self.assertEqual("cancelled", outcome)
        self.assertLess(time.monotonic() - started, 60)
        self.assertNotIn("complete", box.hartsy.names())
        self.assertNotIn("failed", box.hartsy.names())

    def test_a_silent_trainer_is_stopped_and_reported_as_stalled(self):
        box = Sandbox(self, mode="hang")
        box.job["stall"] = {"startupSeconds": 600, "stepSeconds": 600, "silenceSeconds": 1}
        with contextlib.redirect_stdout(io.StringIO()):
            outcome = box.run().execute()
        self.assertEqual("failed", outcome)
        self.assertEqual("stalled", box.hartsy.last("failed")["errorClass"])

    def test_a_bad_config_fails_before_anything_is_downloaded(self):
        box = Sandbox(self)
        box.job["configYaml"] = "config: [not, an, object]"
        with contextlib.redirect_stdout(io.StringIO()):
            outcome = box.run().execute()
        self.assertEqual("failed", outcome)
        self.assertEqual("bad_config", box.hartsy.last("failed")["errorClass"])
        self.assertEqual([], box.downloads)
        self.assertNotIn("trainer-exited", box.hartsy.names())

    def test_a_restarted_worker_process_uploads_what_is_on_disk_and_does_not_train_again(self):
        """The first process died after the trainer finished. The second finds the files and reports them."""
        box = Sandbox(self)
        out = box.output / "fox"
        (out / "samples").mkdir(parents=True)
        (out / "samples" / "1796017645611__000000000_0.jpg").write_bytes(b"sample")
        (out / "fox.safetensors").write_bytes(safetensors(b"weights"))
        loss_database(out / "loss_log.db", [(20, 0.3)])
        (box.work / "run-state.json").write_text(json.dumps({"trainerStarted": True, "trainerExit": 0}), encoding="utf-8")
        (box.toolkit / "run.py").write_text("raise SystemExit('the trainer must not start again')", encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()):
            outcome = box.run().execute()
        self.assertEqual("completed", outcome)
        self.assertEqual([], box.downloads)
        paths = {entry["path"] for entry in box.hartsy.last("complete")["files"]}
        self.assertIn("model/fox.safetensors", paths)
        self.assertIn("samples/1796017645611__000000000_0.jpg", paths)

    def test_a_worker_that_restarts_mid_training_reports_failure_and_keeps_the_saves(self):
        box = Sandbox(self)
        out = box.output / "fox"
        out.mkdir(parents=True)
        (out / "fox_000000010.safetensors").write_bytes(safetensors(b"checkpoint"))
        (box.work / "run-state.json").write_text(json.dumps({"trainerStarted": True}), encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()):
            outcome = box.run().execute()
        self.assertEqual("failed", outcome)
        failed = box.hartsy.last("failed")
        self.assertEqual("worker_restarted", failed["errorClass"])
        self.assertEqual(["uploaded"], [entry["outcome"] for entry in failed["files"] if entry["kind"] == "checkpoint"])


class UploadTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.hartsy = FakeHartsy({})
        self.storage = FakeStorage()
        self.now = 0.0
        self.client = worker.HartsyClient("https://hartsy.example", "71", TOKEN, ORIGINS["callback"], session=self.hartsy, pause=lambda _: None)
        self.uploader = worker.TusUploader(ORIGINS["upload"], session=self.storage, chunk_bytes=100)

    def queue(self):
        return worker.UploadQueue(self.client, self.uploader, self.root / "upload-state.json", clock=lambda: self.now)

    def file(self, name="save.safetensors", size=1000):
        path = self.root / name
        path.write_bytes(os.urandom(size))
        return path

    def settle(self, queue, rounds=40):
        with contextlib.redirect_stdout(io.StringIO()):
            for _ in range(rounds):
                self.now += 300
                if not queue.pump():
                    break

    def test_an_upload_cut_off_mid_file_continues_from_where_storage_stopped(self):
        path = self.file()
        queue = self.queue()
        queue.add("checkpoints/save.safetensors", "checkpoint", path, step=10)
        self.storage.fail_patches = 2
        self.settle(queue)
        entry = queue.manifest()[0]
        self.assertEqual("uploaded", entry["outcome"])
        self.assertEqual(path.read_bytes(), bytes(self.storage.uploads[entry["artifactId"]]))
        self.assertEqual(1, self.hartsy.names().count("file"))

    def test_storage_that_is_down_and_comes_back_loses_nothing(self):
        path = self.file()
        queue = self.queue()
        queue.add("samples/a.jpg", "sample", path)
        self.storage.down = True
        self.settle(queue, rounds=5)
        self.assertEqual("waiting", queue.manifest()[0]["outcome"])
        self.storage.down = False
        self.settle(queue)
        entry = queue.manifest()[0]
        self.assertEqual("uploaded", entry["outcome"])
        self.assertEqual(path.read_bytes(), bytes(self.storage.uploads[entry["artifactId"]]))

    def test_a_restarted_worker_process_carries_on_with_the_queue_on_disk(self):
        path = self.file()
        first = self.queue()
        first.add("checkpoints/save.safetensors", "checkpoint", path, step=250)
        second = self.queue()
        self.assertTrue(second.knows("checkpoints/save.safetensors"))
        self.settle(second)
        entry = second.manifest()[0]
        self.assertEqual(("uploaded", 250), (entry["outcome"], entry["step"]))

    def test_a_queued_file_that_is_gone_after_a_restart_is_reported_not_saved(self):
        path = self.file()
        self.queue().add("samples/a.jpg", "sample", path)
        path.unlink()
        self.assertEqual("not_saved", self.queue().manifest()[0]["outcome"])

    def test_an_expired_upload_token_is_replaced_and_the_upload_goes_through(self):
        path = self.file()
        queue = self.queue()
        queue.add("samples/a.jpg", "sample", path)
        self.storage.reject_tokens = 1
        self.settle(queue)
        self.assertEqual("uploaded", queue.manifest()[0]["outcome"])
        self.assertEqual(2, self.hartsy.names().count("file"))

    def test_files_still_waiting_when_the_grace_period_ends_are_reported_not_saved(self):
        queue = self.queue()
        queue.add("samples/a.jpg", "sample", self.file())
        self.storage.down = True
        with contextlib.redirect_stdout(io.StringIO()):
            queue.drain(0.2, sleep=lambda seconds: setattr(self, "now", self.now + 1))
        self.assertEqual("not_saved", queue.manifest()[0]["outcome"])

    def test_a_refused_file_is_final_and_does_not_block_the_rest(self):
        queue = self.queue()
        queue.add("samples/a.jpg", "sample", self.file("a.jpg"))
        queue.add("samples/b.jpg", "sample", self.file("b.jpg"))
        original = self.hartsy.request

        def refuse_first(method, url, **arguments):
            if url.endswith("/file") and json.loads(arguments["data"])["path"] == "samples/a.jpg":
                return Reply(422, {"error": "too many files"})
            return original(method, url, **arguments)

        self.hartsy.request = refuse_first
        self.settle(queue)
        self.assertEqual({"samples/a.jpg": "refused", "samples/b.jpg": "uploaded"}, {entry["path"]: entry["outcome"] for entry in queue.manifest()})

    def test_a_closed_queue_changes_no_outcome_afterwards(self):
        """Once the queue has reported a file as not saved, a late upload attempt cannot turn it into uploaded."""
        queue = self.queue()
        queue.add("samples/a.jpg", "sample", self.file("a.jpg"))
        self.storage.down = True
        with contextlib.redirect_stdout(io.StringIO()):
            queue.drain(0)
        self.storage.down = False
        self.now += 10_000
        self.assertFalse(queue.pump())
        self.assertEqual("not_saved", queue.manifest()[0]["outcome"])
        self.assertEqual({}, self.storage.uploads)

    def test_an_upload_stops_between_chunks_when_the_queue_closes(self):
        path = self.file(size=1000)
        slot = {"tusEndpoint": "https://storage.example/api/tus/uploads", "uploadToken": UPLOAD_TOKEN, "uploadId": "x"}
        location = self.uploader.create(path, slot, "0" * 64)
        stop = worker.threading.Event()
        stop.set()
        with self.assertRaises(worker.UploadAborted):
            self.uploader.send(path, location, 0, stop)
        self.assertEqual(0, len(self.storage.uploads["x"]))

    def test_a_redirect_from_storage_does_not_count_as_a_stored_chunk(self):
        path = self.file(size=300)
        slot = {"tusEndpoint": "https://storage.example/api/tus/uploads", "uploadToken": UPLOAD_TOKEN, "uploadId": "x"}
        location = self.uploader.create(path, slot, "0" * 64)
        self.storage.patch = lambda *arguments, **keywords: Reply(302, None, {"Location": "https://elsewhere.example/"})
        with self.assertRaises(ConnectionError):
            self.uploader.send(path, location, 0)

    def test_a_queue_that_cannot_write_its_state_keeps_uploading(self):
        path = self.file()
        queue = self.queue()
        queue.add("samples/a.jpg", "sample", path)
        with mock.patch.object(Path, "write_text", side_effect=OSError(28, "No space left on device")):
            self.settle(queue)
        self.assertEqual("uploaded", queue.manifest()[0]["outcome"])

    def test_an_upload_endpoint_outside_the_allowlist_is_never_contacted(self):
        slot = {"tusEndpoint": "https://elsewhere.example/api/tus/uploads", "uploadToken": UPLOAD_TOKEN, "uploadId": "x"}
        with self.assertRaisesRegex(ValueError, "not allowlisted"):
            self.uploader.create(self.file(), slot, "0" * 64)
        self.assertEqual({}, self.storage.uploads)


class TrainerOutputTests(unittest.TestCase):
    def output(self, text):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        collected = worker.TrainerOutput(Path(temporary.name) / "training-log.txt")
        collected.feed(io.BytesIO(text.encode()))
        return collected

    def test_the_real_exception_is_found_under_progress_bar_redraws(self):
        text = "Loading\n\r 10%|#         | 45/1500 [00:30<16:00, 1.5it/s]\rTraceback (most recent call last):\n  File \"run.py\", line 9\nRuntimeError: CUDA out of memory\n\r 10%|#         | 45/1500 [00:31<16:00, 1.5it/s]\n"
        collected = self.output(text)
        detail = worker.extract_error(collected.lines())
        self.assertEqual("Traceback (most recent call last):\n  File \"run.py\", line 9\nRuntimeError: CUDA out of memory", detail)
        self.assertEqual("out_of_memory", worker.classify_error(detail))

    def test_a_traceback_glued_to_the_end_of_a_progress_bar_is_kept(self):
        """tqdm does not end its line, so the first line of the traceback arrives on the same line as the bar."""
        text = " 10%|#         | 45/1500 [00:30<16:00, 1.5it/s]Traceback (most recent call last):\n  File \"run.py\", line 9\ntorch.OutOfMemoryError: CUDA out of memory\n"
        collected = self.output(text)
        self.assertEqual("Traceback (most recent call last):\n  File \"run.py\", line 9\ntorch.OutOfMemoryError: CUDA out of memory", worker.extract_error(collected.lines()))

    def test_a_line_that_cannot_be_handled_does_not_stop_the_reader(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        collected = worker.TrainerOutput(Path(temporary.name) / "training-log.txt")
        calls = []

        def sometimes(text):
            calls.append(text)
            if len(calls) == 1:
                raise RuntimeError("Set changed size during iteration")

        with mock.patch.object(collected, "line", side_effect=sometimes), contextlib.redirect_stdout(io.StringIO()):
            collected.feed(io.BytesIO(b"first\nsecond\nthird\n"))
        self.assertEqual(["first", "second", "third"], calls)

    def test_without_a_traceback_the_last_error_line_is_reported(self):
        collected = self.output("starting\nValueError: bad rank\nshutting down\n\r 5%|  | 1/20 [00:01<00:10, 1.0s/it]\n")
        self.assertEqual("ValueError: bad rank", worker.extract_error(collected.lines()))

    def test_error_kinds_are_named_from_the_trainers_words(self):
        self.assertEqual("gated_model", worker.classify_error("huggingface_hub.errors.GatedRepoError: 403 Client Error"))
        self.assertEqual("disk_full", worker.classify_error("OSError: [Errno 28] No space left on device"))
        self.assertEqual("download_failed", worker.classify_error("requests.exceptions.ConnectionError: reset"))
        self.assertEqual("unknown", worker.classify_error("KeyError: 'lr'"))

    def test_a_secret_in_trainer_output_is_not_kept(self):
        worker.register_secret("hf_secret_value_123")
        self.addCleanup(worker._secrets.discard, "hf_secret_value_123")
        collected = self.output("using token hf_secret_value_123\n")
        self.assertEqual(["using token [redacted]"], collected.lines())

    def test_the_log_stops_at_its_size_limit(self):
        with mock.patch.object(worker, "MAX_LOG_BYTES", 200):
            collected = self.output("".join(f"line {index} of plenty\n" for index in range(100)))
        size = collected._log_path.stat().st_size
        self.assertLess(size, 300)
        self.assertIn("size limit", collected._log_path.read_text(encoding="utf-8"))


class WatchdogTests(unittest.TestCase):
    def job(self):
        return mock.Mock(stall={"startupSeconds": 3600, "stepSeconds": 3600, "silenceSeconds": 1200})

    def test_a_slow_model_load_that_keeps_printing_is_left_alone(self):
        self.assertIsNone(worker.stall_reason(self.job(), now=3000, started=0, last_step=0, last_step_at=0, last_output=2990))

    def test_a_load_that_never_reaches_a_first_step_is_stopped(self):
        self.assertIn("first step", worker.stall_reason(self.job(), now=3700, started=0, last_step=0, last_step_at=0, last_output=3690))

    def test_a_slow_checkpoint_write_between_steps_is_left_alone(self):
        self.assertIsNone(worker.stall_reason(self.job(), now=5000, started=0, last_step=250, last_step_at=3000, last_output=4990))

    def test_a_trainer_that_prints_nothing_and_does_nothing_is_stopped(self):
        self.assertIn("printed nothing", worker.stall_reason(self.job(), now=5000, started=0, last_step=250, last_step_at=3700, last_output=3700))

    def test_a_trainer_that_talks_but_never_finishes_a_step_is_stopped(self):
        self.assertIn("did not finish a step", worker.stall_reason(self.job(), now=8000, started=0, last_step=250, last_step_at=4000, last_output=7990))


class ScannerAndLossTests(unittest.TestCase):
    def test_sample_names_give_the_step_not_the_timestamp(self):
        match = worker.SAMPLE_NAME.match("1796017645611__000000250_1.jpg")
        self.assertEqual((250, 1), (int(match.group(1)), int(match.group(2))))
        self.assertIsNone(worker.SAMPLE_NAME.match("sample_step_25.png"))

    def test_a_save_being_written_is_not_taken_until_it_stops_growing(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "run_000000250.safetensors"
            sizes = {}
            later = time.time() + 60
            path.write_bytes(b"a" * 10)
            self.assertFalse(worker.is_settled(path, sizes, minimum_age=5, now=later))
            path.write_bytes(b"a" * 20)
            self.assertFalse(worker.is_settled(path, sizes, minimum_age=5, now=later))
            self.assertTrue(worker.is_settled(path, sizes, minimum_age=5, now=later))
            self.assertFalse(worker.is_settled(path, sizes, minimum_age=3600, now=later))

    def test_a_safetensors_file_is_whole_only_when_it_is_as_long_as_its_header_says(self):
        with tempfile.TemporaryDirectory() as temporary:
            whole = Path(temporary) / "whole.safetensors"
            whole.write_bytes(safetensors(b"x" * 500))
            cut = Path(temporary) / "cut.safetensors"
            cut.write_bytes(whole.read_bytes()[:-100])
            junk = Path(temporary) / "junk.safetensors"
            junk.write_bytes(b"not a safetensors file at all")
            self.assertTrue(worker.is_whole_safetensors(whole))
            self.assertFalse(worker.is_whole_safetensors(cut))
            self.assertFalse(worker.is_whole_safetensors(junk))
            self.assertFalse(worker.is_whole_safetensors(Path(temporary) / "missing.safetensors"))

    def test_only_a_loss_is_read_as_the_loss(self):
        with tempfile.TemporaryDirectory() as temporary:
            database = Path(temporary) / "loss_log.db"
            connection = sqlite3.connect(database)
            connection.executescript(
                """
                CREATE TABLE metric_keys (key TEXT PRIMARY KEY, first_seen_step INTEGER, last_seen_step INTEGER);
                CREATE TABLE metrics (step INTEGER NOT NULL, key TEXT NOT NULL, value_real REAL, value_text TEXT, PRIMARY KEY (step, key));
                INSERT INTO metric_keys VALUES ('learning_rate', 1, 1);
                INSERT INTO metrics VALUES (10, 'learning_rate', 0.0001, NULL);
                """
            )
            connection.commit()
            connection.close()
            self.assertEqual([], worker.read_loss(database))

    def test_loss_points_added_while_a_report_is_on_its_way_are_kept(self):
        status = worker.Status(step=5, total_steps=10, new_loss=[(1, 0.9), (2, 0.8)])

        class Client:
            def progress(self, payload):
                status.new_loss.append((3, 0.7))  # the run adds a point while the report is in flight
                return {}

        worker.Heartbeat(Client(), status, None, lambda: [], "A40").beat()
        self.assertEqual([(3, 0.7)], status.new_loss)

    def test_loss_that_is_not_a_number_is_left_out(self):
        with tempfile.TemporaryDirectory() as temporary:
            database = Path(temporary) / "loss_log.db"
            loss_database(database, [(10, 0.42), (20, float("nan")), (30, float("inf")), (40, 0.18)])
            self.assertEqual([(10, 0.42), (40, 0.18)], worker.read_loss(database))
            self.assertEqual([(40, 0.18)], worker.read_loss(database, after_step=10))
            self.assertEqual([], worker.read_loss(Path(temporary) / "missing.db"))

    def test_a_heartbeat_with_no_finite_loss_is_still_valid_json(self):
        hartsy = FakeHartsy({})
        client = worker.HartsyClient("https://hartsy.example", "71", TOKEN, ORIGINS["callback"], session=hartsy)
        status = worker.Status(loss=float("nan"), step=5, total_steps=10)
        worker.Heartbeat(client, status, None, lambda: [], "A40").beat()
        self.assertIsNone(hartsy.last("progress")["loss"])

    def test_a_long_loss_curve_is_thinned_and_keeps_its_last_point(self):
        points = [(step, 1.0 / step) for step in range(1, 10001)]
        thinned = worker.thin(points, limit=2000)
        self.assertLessEqual(len(thinned), 2001)
        self.assertEqual([10000, 1.0 / 10000], thinned[-1])


class EnvironmentTests(unittest.TestCase):
    SOURCE = {"PATH": "/usr/bin", "HF_HOME": "/workspace/hf-cache", "TOKENIZERS_PARALLELISM": "false", "RUNPOD_API_KEY": "rp", "RUNPOD_POD_ID": "pod", "HARTSY_WORKER_TOKEN": "t", "HARTSY_CALLBACK_URL": "https://hartsy.example", "HF_TOKEN": "hf", "AWS_SECRET_ACCESS_KEY": "s"}

    def job(self, needs_token, offline):
        return mock.Mock(trainer_needs_hf_token=needs_token, trainer_offline=offline)

    def test_the_trainer_gets_no_pod_key_and_no_worker_token(self):
        environment = worker.trainer_environment(self.job(True, False), self.SOURCE)
        self.assertEqual({"PATH": "/usr/bin", "HF_HOME": "/workspace/hf-cache", "TOKENIZERS_PARALLELISM": "false", "HF_TOKEN": "hf"}, environment)

    def test_a_trainer_that_needs_no_token_gets_none_and_one_that_runs_offline_is_told_so(self):
        environment = worker.trainer_environment(self.job(False, True), self.SOURCE)
        self.assertNotIn("HF_TOKEN", environment)
        self.assertEqual("1", environment["HF_HUB_OFFLINE"])


class ModelDownloadTests(unittest.TestCase):
    def job(self):
        return mock.Mock(models=[{"repo": "krea/Krea-2-Turbo", "allowPatterns": ["transformer/*"]}], model_bytes=0)

    def test_a_download_that_fails_twice_and_then_works_is_a_success(self):
        calls = []

        def flaky(repo, revision, patterns, token):
            calls.append(patterns)
            if len(calls) < 3:
                raise ConnectionError("reset")

        with contextlib.redirect_stdout(io.StringIO()):
            worker.download_models(self.job(), "hf", flaky, pause=lambda _: None)
        self.assertEqual([["transformer/*"]] * 3, calls)

    def test_a_download_that_never_works_fails_with_its_kind(self):
        def gated(*_):
            raise RuntimeError("GatedRepoError: Access to model krea/Krea-2-Turbo is restricted")

        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(worker.WorkerError) as raised:
            worker.download_models(self.job(), "hf", gated, pause=lambda _: None)
        self.assertEqual("gated_model", raised.exception.error_class)

    def test_too_little_disk_fails_before_the_download_starts(self):
        job = mock.Mock(models=[{"repo": "x/y"}], model_bytes=10**18)
        download = mock.Mock()
        with tempfile.TemporaryDirectory() as temporary, mock.patch.object(worker, "WORK_ROOT", Path(temporary)):
            with self.assertRaises(worker.WorkerError) as raised:
                worker.download_models(job, None, download)
        self.assertEqual("disk_full", raised.exception.error_class)
        download.assert_not_called()


class ContractTests(unittest.TestCase):
    def test_identifiers_cannot_escape_worker_paths(self):
        self.assertEqual("aitk-job-123", worker.require_identifier("aitk-job-123", "sessionId"))
        with self.assertRaisesRegex(ValueError, "unsupported characters"):
            worker.require_identifier("../../outside", "sessionId")

    def test_installed_revision_must_match_contract(self):
        with mock.patch.dict(os.environ, {"AI_TOOLKIT_REVISION": worker.EXPECTED_REVISION}):
            worker.validate_installed_revision()
        with mock.patch.dict(os.environ, {"AI_TOOLKIT_REVISION": "wrong"}):
            with self.assertRaisesRegex(RuntimeError, "does not match"):
                worker.validate_installed_revision()

    def test_worker_owned_paths_cannot_escape(self):
        worker.validate_process_paths({"training_folder": str(worker.OUTPUT_ROOT), "datasets": [{"folder_path": str(worker.DATASET_ROOT / "subject"), "mask_path": str(worker.DATASET_ROOT / "masks")}]})
        with self.assertRaisesRegex(ValueError, "must stay inside"):
            worker.validate_process_paths({"training_folder": str(worker.OUTPUT_ROOT), "datasets": [{"folder_path": "/tmp/outside"}]})

    def test_archive_extraction_rejects_traversal_and_symlinks(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            destination = root / "dataset"
            destination.mkdir()
            with zipfile.ZipFile(root / "safe.zip", "w") as archive:
                archive.writestr("subject/image.png", b"image")
            worker.extract_archive(root / "safe.zip", destination)
            self.assertEqual(b"image", (destination / "subject/image.png").read_bytes())
            with zipfile.ZipFile(root / "traversal.zip", "w") as archive:
                archive.writestr("../outside.txt", b"unsafe")
            with self.assertRaisesRegex(ValueError, "unsafe path"):
                worker.extract_archive(root / "traversal.zip", destination)
            link = zipfile.ZipInfo("link")
            link.create_system = 3
            link.external_attr = (stat.S_IFLNK | 0o777) << 16
            with zipfile.ZipFile(root / "symlink.zip", "w") as archive:
                archive.writestr(link, "target")
            with self.assertRaisesRegex(ValueError, "symbolic links"):
                worker.extract_archive(root / "symlink.zip", destination)

    def test_dataset_origins_and_redirects_are_checked_before_requests(self):
        allowed = {"https://storage.example"}
        with mock.patch.object(worker.requests, "get") as request:
            with self.assertRaisesRegex(ValueError, "not allowlisted"):
                worker.open_dataset_response("https://metadata.example/dataset.zip", allowed)
            request.assert_not_called()
        redirect = mock.Mock(status_code=302, headers={"location": "https://metadata.example/private"})
        with mock.patch.object(worker.requests, "get", return_value=redirect) as request:
            with self.assertRaisesRegex(ValueError, "not allowlisted"):
                worker.open_dataset_response("https://storage.example/dataset.zip", allowed)
            request.assert_called_once_with("https://storage.example/dataset.zip", stream=True, timeout=(20, 300), allow_redirects=False)

    def test_a_callback_address_outside_the_allowlist_is_refused(self):
        with self.assertRaisesRegex(ValueError, "not allowlisted"):
            worker.HartsyClient("https://evil.example", "71", TOKEN, ORIGINS["callback"])
        with self.assertRaisesRegex(ValueError, "HTTPS"):
            worker.HartsyClient("http://hartsy.example", "71", TOKEN, ORIGINS["callback"])

    def test_the_origins_in_the_image_are_plain_https_origins(self):
        origins = worker.load_origins()
        self.assertEqual({"callback", "upload", "dataset"}, set(origins))
        with tempfile.TemporaryDirectory() as temporary:
            bad = Path(temporary) / "origins.json"
            bad.write_text(json.dumps({"callback": ["https://hartsy.ai/path"], "upload": ["https://s.example"], "dataset": ["https://s.example"]}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "must not carry a path"):
                worker.load_origins(bad)

    def test_a_redirect_is_not_an_answer_from_hartsy(self):
        hartsy = FakeHartsy({})
        hartsy.request = lambda method, url, **arguments: Reply(302, None, {"Location": "https://elsewhere.example/"})
        client = worker.HartsyClient("https://hartsy.example", "71", TOKEN, ORIGINS["callback"], session=hartsy, pause=lambda _: None)
        reached = client.last_reached
        with self.assertRaises(ConnectionError):
            client.complete({"files": []})
        self.assertEqual(reached, client.last_reached)

    def test_an_ended_run_never_exits_with_the_code_python_crashes_with(self):
        import entrypoint
        self.assertNotIn(1, {worker.EXIT_COMPLETED, worker.EXIT_FAILED, worker.EXIT_COULD_NOT_START})
        self.assertEqual({worker.EXIT_COMPLETED, worker.EXIT_FAILED, worker.EXIT_COULD_NOT_START}, entrypoint.EXPECTED_EXIT_CODES)

    def test_job_numbers_that_are_not_numbers_are_a_bad_config(self):
        payload = {
            "contractVersion": 3, "sessionId": "aitk-71", "aiToolkitRevision": worker.EXPECTED_REVISION,
            "configYaml": worker.yaml.safe_dump({"config": {"name": "fox", "process": [{"training_folder": str(worker.OUTPUT_ROOT), "datasets": [{"folder_path": str(worker.DATASET_ROOT / "a")}]}]}}),
            "datasetUrls": ["https://storage.example/dataset.zip"], "uploadGraceSeconds": "soon",
        }
        with self.assertRaises(worker.WorkerError) as raised:
            worker.parse_job(payload)
        self.assertEqual("bad_config", raised.exception.error_class)

    def test_a_refusal_from_hartsy_is_not_retried(self):
        hartsy = FakeHartsy({})
        hartsy.refuse_final = True
        client = worker.HartsyClient("https://hartsy.example", "71", TOKEN, ORIGINS["callback"], session=hartsy, pause=lambda _: None)
        with self.assertRaises(worker.Refused):
            client.complete({"files": []})
        self.assertEqual(1, hartsy.names().count("complete"))


if __name__ == "__main__":
    unittest.main()
