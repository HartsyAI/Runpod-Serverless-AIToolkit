"""Hartsy's AI Toolkit training worker. One RunPod pod runs one training.

The pod is given three values: where Hartsy is, which training this is, and a token for it. The worker asks Hartsy for
the job, downloads the dataset and the model, runs AI Toolkit, and sends every file the run writes straight to Hartsy's
storage as it appears. Nothing is read from or written to RunPod's own storage, and nothing depends on RunPod keeping a
record of the job. The container disk is wiped when the pod restarts, so a file that has not been uploaded yet does not
survive a pod restart; files are uploaded as soon as they are complete to keep that window small.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import mimetypes
import os
import re
import shutil
import signal
import sqlite3
import stat
import subprocess
import sys
import threading
import time
import urllib.parse
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import requests
import yaml


CONTRACT_VERSION = 3
EXPECTED_REVISION = "89680b0e84a6aa0540d44b93025056b128369e54"
TOOLKIT_ROOT = Path(os.getenv("AI_TOOLKIT_ROOT", "/app/ai-toolkit")).resolve()
WORK_ROOT = Path(os.getenv("AITK_WORK_ROOT", "/workspace")).resolve()
DATASET_ROOT = Path("/dataset").resolve()
OUTPUT_ROOT = (WORK_ROOT / "output").resolve()
ORIGINS_FILE = Path(__file__).with_name("origins.json")
MAX_ARCHIVE_BYTES = max(1, int(os.getenv("AITK_MAX_ARCHIVE_BYTES", str(4 * 1024**3))))
MAX_EXTRACTED_BYTES = max(1, int(os.getenv("AITK_MAX_EXTRACTED_BYTES", str(8 * 1024**3))))
MAX_DATASET_ARCHIVES = max(1, int(os.getenv("AITK_MAX_DATASET_ARCHIVES", "8")))
# What the worker process exits with. None of them is 1, which is what Python exits with when it crashes, so the
# entrypoint can tell an ended run from a dead worker.
EXIT_COMPLETED, EXIT_FAILED, EXIT_COULD_NOT_START = 0, 10, 11
MAX_CONFIG_BYTES = 2 * 1024 * 1024
MAX_LOG_BYTES = 5 * 1024 * 1024
MAX_ERROR_DETAIL_CHARS = 4096
TUS_CHUNK_BYTES = 32 * 1024 * 1024
SAMPLE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".mp4", ".mp3", ".wav", ".flac", ".ogg"}
# AI Toolkit names a sample "<milliseconds>__<step>_<prompt index>.<ext>".
SAMPLE_NAME = re.compile(r"^\d+__(\d+)_(\d+)\.")
# AI Toolkit names a save made part-way through "<name>_<step, zero padded>.safetensors".
CHECKPOINT_NAME = re.compile(r"_(\d{6,})\.safetensors$", re.IGNORECASE)
SAFE_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
PROGRESS_BAR = re.compile(r"\d+%\|.*\||\|\s*\d+/\d+\s*\[|\d+(\.\d+)?\s?(it/s|s/it)\b")
ERROR_LINE = re.compile(r"^\s*[\w.]*(Error|Exception)\b.*:")
# tqdm does not end its line, so what the trainer prints next is glued to the end of the bar.
AFTER_PROGRESS_BAR = re.compile(r"^.*(?:it/s|s/it)\]?")
REDIRECT_STATUSES = {301, 302, 303, 307, 308}
MAX_DATASET_REDIRECTS = 5
DEFAULT_STALL = {"startupSeconds": 3600, "stepSeconds": 3600, "silenceSeconds": 1200}
SECRET_ENVIRONMENT = re.compile(r"(^|_)(KEY|TOKEN|SECRET|PASSWORD)(_|$)", re.IGNORECASE)

ERROR_CLASSES: list[tuple[str, re.Pattern[str]]] = [
    ("out_of_memory", re.compile(r"CUDA out of memory|OutOfMemoryError|CUBLAS_STATUS_ALLOC_FAILED", re.IGNORECASE)),
    ("disk_full", re.compile(r"No space left on device", re.IGNORECASE)),
    ("gated_model", re.compile(r"GatedRepoError|gated repo|Access to model .* is restricted|401 Client Error", re.IGNORECASE)),
    ("download_failed", re.compile(r"LocalEntryNotFoundError|HfHubHTTPError|IncompleteRead|ReadTimeout|ConnectionError|Connection reset", re.IGNORECASE)),
]


class WorkerError(RuntimeError):
    """A failure with the class Hartsy shows the trainer for it."""

    def __init__(self, error_class: str, message: str, detail: str | None = None):
        super().__init__(message)
        self.error_class = error_class
        self.detail = detail


# ---------------------------------------------------------------------------------------------------------------------
# Secrets never reach a log line or an error report.
# ---------------------------------------------------------------------------------------------------------------------

_secrets: set[str] = set()


def register_secret(value: str | None) -> None:
    """Remember a value that must never be printed or reported."""
    if value and len(value) >= 6:
        _secrets.add(value)


def scrub(text: str) -> str:
    """Replace every registered secret in a piece of text."""
    for secret in tuple(_secrets):
        text = text.replace(secret, "[redacted]")
    return text


def log(message: str) -> None:
    """Print one worker line to the pod log."""
    print(scrub(f"[worker] {message}"), flush=True)


# ---------------------------------------------------------------------------------------------------------------------
# Origins the worker may talk to. They are part of the image, so a changed pod setting cannot point the worker elsewhere.
# ---------------------------------------------------------------------------------------------------------------------

def require_https_url(url: str, label: str) -> str:
    """Validate an absolute HTTPS URL without embedded credentials."""
    parsed = urllib.parse.urlsplit(url)
    try:
        parsed.port
    except ValueError as error:
        raise ValueError(f"{label} is not a valid URL") from error
    if parsed.scheme.lower() != "https" or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError(f"{label} must be an absolute HTTPS URL without credentials")
    return url


def url_origin(url: str, label: str) -> str:
    """Return the normalized HTTPS origin of a URL."""
    parsed = urllib.parse.urlsplit(require_https_url(url, label))
    host = parsed.hostname.lower()
    authority = f"[{host}]" if ":" in host else host
    if parsed.port and parsed.port != 443:
        authority = f"{authority}:{parsed.port}"
    return f"https://{authority}"


def load_origins(path: Path | None = None) -> dict[str, set[str]]:
    """Read the callback, upload and dataset origins baked into the image."""
    raw = json.loads((path or ORIGINS_FILE).read_text(encoding="utf-8"))
    origins: dict[str, set[str]] = {}
    for purpose in ("callback", "upload", "dataset"):
        values = raw.get(purpose)
        if not isinstance(values, list) or not values:
            raise RuntimeError(f"origins.json must list at least one {purpose} origin")
        origins[purpose] = set()
        for value in values:
            parsed = urllib.parse.urlsplit(require_https_url(str(value), f"{purpose} origin"))
            if parsed.path not in {"", "/"} or parsed.query or parsed.fragment:
                raise ValueError(f"{purpose} origins must not carry a path, query or fragment")
            origins[purpose].add(url_origin(str(value), f"{purpose} origin"))
    return origins


def require_allowed(url: str, allowed: set[str], label: str) -> str:
    """Refuse a URL whose origin is not one the image allows."""
    if url_origin(url, label) not in allowed:
        raise ValueError(f"{label} origin is not allowlisted")
    return url


# ---------------------------------------------------------------------------------------------------------------------
# The job: validation of what Hartsy sent.
# ---------------------------------------------------------------------------------------------------------------------

def require_identifier(value: Any, label: str) -> str:
    """Return a path-safe identifier."""
    if not isinstance(value, str) or not SAFE_IDENTIFIER.fullmatch(value.strip()):
        raise ValueError(f"{label} is missing or contains unsupported characters")
    return value.strip()


def validate_installed_revision() -> None:
    """Ensure the image and Hartsy use the same AI Toolkit commit."""
    actual = os.getenv("AI_TOOLKIT_REVISION", "").strip()
    if not actual and (TOOLKIT_ROOT / ".git").exists():
        result = subprocess.run(["git", "-C", str(TOOLKIT_ROOT), "rev-parse", "HEAD"], check=True, capture_output=True, text=True, timeout=10)
        actual = result.stdout.strip()
    if actual != EXPECTED_REVISION:
        raise RuntimeError(f"Installed AI Toolkit revision {actual or 'unknown'} does not match {EXPECTED_REVISION}")


def validate_process_paths(process: dict[str, Any]) -> None:
    """Keep the training folder and every dataset path inside worker-owned roots."""
    training_folder = Path(str(process.get("training_folder", ""))).resolve()
    if training_folder != OUTPUT_ROOT:
        raise ValueError(f"config.process[0].training_folder must be {OUTPUT_ROOT}")
    datasets = process.get("datasets")
    if not isinstance(datasets, list) or not datasets:
        raise ValueError("config.process[0].datasets must contain at least one dataset")
    for index, dataset in enumerate(datasets):
        if not isinstance(dataset, dict):
            raise ValueError(f"config.process[0].datasets[{index}] must be an object")
        for key, value in dataset.items():
            if value is None or not (key.endswith("_path") or re.search(r"_path_\d+$", key)):
                continue
            path = Path(str(value)).resolve()
            if path != DATASET_ROOT and DATASET_ROOT not in path.parents:
                raise ValueError(f"config.process[0].datasets[{index}].{key} must stay inside {DATASET_ROOT}")


@dataclass
class Job:
    """One training, as Hartsy describes it."""

    session_id: str
    config_yaml: str
    run_name: str
    total_steps: int
    dataset_urls: list[str]
    models: list[dict[str, Any]]
    sample_prompts: list[str]
    stall: dict[str, int]
    trainer_offline: bool
    trainer_needs_hf_token: bool
    dataset_bytes: int
    model_bytes: int
    checkpoint_bytes: int
    upload_grace_seconds: int
    orphan_seconds: int


def parse_job(payload: dict[str, Any]) -> Job:
    """Validate the job before anything is downloaded, so a bad job fails in seconds."""
    if payload.get("contractVersion") != CONTRACT_VERSION:
        raise WorkerError("bad_config", f"Unsupported contractVersion; expected {CONTRACT_VERSION}")
    if payload.get("aiToolkitRevision") != EXPECTED_REVISION:
        raise WorkerError("bad_config", "Hartsy and the AI Toolkit worker revisions do not match")
    try:
        session_id = require_identifier(payload.get("sessionId"), "sessionId")
        config_yaml = payload.get("configYaml")
        if not isinstance(config_yaml, str) or not config_yaml.strip():
            raise ValueError("configYaml is required")
        if len(config_yaml.encode("utf-8")) > MAX_CONFIG_BYTES:
            raise ValueError("AI Toolkit config is too large")
        config = yaml.safe_load(config_yaml)
        if not isinstance(config, dict) or not isinstance(config.get("config"), dict):
            raise ValueError("configYaml must contain a config object")
        processes = config["config"].get("process")
        if not isinstance(processes, list) or len(processes) != 1 or not isinstance(processes[0], dict):
            raise ValueError("configYaml must contain exactly one process object")
        process = processes[0]
        validate_process_paths(process)
        run_name = require_identifier(str(config["config"].get("name", "")), "config.name")
        output_dir = (OUTPUT_ROOT / run_name).resolve()
        if OUTPUT_ROOT not in output_dir.parents:
            raise ValueError("Unsafe AI Toolkit output path")
        urls = payload.get("datasetUrls")
        if not isinstance(urls, list) or not urls or not all(isinstance(url, str) and url.strip() for url in urls):
            raise ValueError("datasetUrls must contain at least one archive URL")
        if len(urls) > MAX_DATASET_ARCHIVES:
            raise ValueError(f"datasetUrls cannot contain more than {MAX_DATASET_ARCHIVES} archives")
        models = payload.get("models") or []
        if not isinstance(models, list) or not all(isinstance(model, dict) and isinstance(model.get("repo"), str) for model in models):
            raise ValueError("models must be a list of objects with a repo")
    except yaml.YAMLError as error:
        raise WorkerError("bad_config", f"configYaml is not valid YAML: {error}") from error
    except ValueError as error:
        raise WorkerError("bad_config", str(error)) from error

    try:
        return _job_from(payload, session_id, config_yaml, run_name, process, urls, models)
    except (ValueError, TypeError) as error:
        raise WorkerError("bad_config", f"The job has a value that is not a number: {error}") from error


def _job_from(payload: dict[str, Any], session_id: str, config_yaml: str, run_name: str, process: dict[str, Any], urls: list[str], models: list[dict[str, Any]]) -> Job:
    """Build the job once its shape has been checked."""
    prompts = payload.get("samplePrompts")
    if not isinstance(prompts, list):
        prompts = (process.get("sample") or {}).get("prompts") or []
    sample_prompts = [str(prompt.get("prompt", "")) if isinstance(prompt, dict) else str(prompt) for prompt in prompts]
    stall = dict(DEFAULT_STALL)
    for key, value in (payload.get("stall") or {}).items():
        if key in stall and isinstance(value, (int, float)) and value > 0:
            stall[key] = int(value)
    disk = payload.get("disk") or {}
    return Job(
        session_id=session_id,
        config_yaml=config_yaml,
        run_name=run_name,
        total_steps=int((process.get("train") or {}).get("steps", 0) or 0),
        dataset_urls=[url.strip() for url in urls],
        models=models,
        sample_prompts=sample_prompts,
        stall=stall,
        trainer_offline=bool(payload.get("trainerOffline")),
        trainer_needs_hf_token=bool(payload.get("trainerNeedsHfToken", True)),
        dataset_bytes=int(disk.get("datasetBytes") or 0),
        model_bytes=int(disk.get("modelBytes") or 0),
        checkpoint_bytes=int(disk.get("checkpointBytes") or 0),
        upload_grace_seconds=int(payload.get("uploadGraceSeconds") or 3600),
        orphan_seconds=int(payload.get("orphanSeconds") or 3600),
    )


# ---------------------------------------------------------------------------------------------------------------------
# Dataset download and extraction.
# ---------------------------------------------------------------------------------------------------------------------

def reset_directory(path: Path) -> None:
    """Create an empty directory."""
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def require_free_disk(path: Path, needed_bytes: int, what: str) -> None:
    """Fail at once, with a plain reason, when the disk cannot hold what comes next."""
    if needed_bytes <= 0:
        return
    path.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(path).free
    if free < needed_bytes:
        raise WorkerError("disk_full", f"Not enough disk for the {what}: {free // 1024**3} GB free, {math.ceil(needed_bytes / 1024**3)} GB needed")


def open_dataset_response(url: str, allowed: set[str]):
    """Open a dataset URL, checking the origin of the URL and of every redirect before any request is sent."""
    current = url
    for redirect_count in range(MAX_DATASET_REDIRECTS + 1):
        require_allowed(current, allowed, "Dataset archive URL")
        response = requests.get(current, stream=True, timeout=(20, 300), allow_redirects=False)
        if response.status_code in REDIRECT_STATUSES:
            location = response.headers.get("location")
            response.close()
            if not location:
                raise ValueError("Dataset archive redirect is missing a location")
            if redirect_count == MAX_DATASET_REDIRECTS:
                raise ValueError("Dataset archive exceeded the redirect limit")
            current = urllib.parse.urljoin(current, location)
            continue
        try:
            response.raise_for_status()
        except Exception:
            response.close()
            raise
        return response
    raise ValueError("Dataset archive exceeded the redirect limit")


def download_archive(url: str, destination: Path, allowed: set[str], max_bytes: int = MAX_ARCHIVE_BYTES) -> int:
    """Download a dataset archive with a compressed-size limit."""
    with open_dataset_response(url, allowed) as response:
        if int(response.headers.get("content-length", "0") or 0) > max_bytes:
            raise ValueError("Dataset archive is too large")
        downloaded = 0
        with destination.open("wb") as archive:
            for chunk in response.iter_content(1024 * 1024):
                if not chunk:
                    continue
                downloaded += len(chunk)
                if downloaded > max_bytes:
                    raise ValueError("Dataset archive is too large")
                archive.write(chunk)
    return downloaded


def extract_archive(archive_path: Path, destination: Path, max_bytes: int = MAX_EXTRACTED_BYTES) -> int:
    """Extract a ZIP while rejecting traversal, links, duplicates, and zip bombs."""
    with zipfile.ZipFile(archive_path) as archive:
        extracted = 0
        for member in archive.infolist():
            if stat.S_ISLNK(member.external_attr >> 16):
                raise ValueError("Dataset archives cannot contain symbolic links")
            extracted += member.file_size
            if extracted > max_bytes:
                raise ValueError("Extracted dataset is too large")
            target = (destination / member.filename).resolve()
            if target != destination and destination not in target.parents:
                raise ValueError("Dataset archive contains an unsafe path")
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                raise ValueError(f"Dataset archives contain duplicate path: {member.filename}")
            with archive.open(member) as source, target.open("xb") as output:
                shutil.copyfileobj(source, output, length=1024 * 1024)
    return extracted


def prepare_dataset(job: Job, allowed: set[str]) -> None:
    """Download and unpack every dataset archive into the dataset root."""
    reset_directory(DATASET_ROOT)
    require_free_disk(DATASET_ROOT, job.dataset_bytes, "dataset")
    remaining_archive, remaining_extracted = MAX_ARCHIVE_BYTES, MAX_EXTRACTED_BYTES
    for index, url in enumerate(job.dataset_urls):
        archive_path = WORK_ROOT / f"dataset-{index}.zip"
        try:
            try:
                remaining_archive -= download_archive(url, archive_path, allowed, remaining_archive)
                remaining_extracted -= extract_archive(archive_path, DATASET_ROOT, remaining_extracted)
            except (ValueError, zipfile.BadZipFile) as error:
                raise WorkerError("bad_config", f"Dataset archive {index + 1} could not be used: {error}") from error
            except requests.RequestException as error:
                # The archive address is signed, so only the kind of failure is reported.
                raise WorkerError("download_failed", f"Dataset archive {index + 1} could not be downloaded: {type(error).__name__}") from error
        finally:
            archive_path.unlink(missing_ok=True)


# ---------------------------------------------------------------------------------------------------------------------
# Model download, before the trainer starts, with retries and a progress figure.
# ---------------------------------------------------------------------------------------------------------------------

def directory_bytes(path: Path) -> int:
    """Total size of the regular files under a directory."""
    total = 0
    if path.exists():
        for root, _, files in os.walk(path):
            for name in files:
                try:
                    total += os.lstat(os.path.join(root, name)).st_size
                except OSError:
                    continue
    return total


def hub_download(repo: str, revision: str | None, allow_patterns: list[str] | None, token: str | None) -> None:
    """Download one Hugging Face repository snapshot into the cache. Resumes what an earlier attempt left."""
    from huggingface_hub import snapshot_download  # imported here: the test image has no hub client

    snapshot_download(repo_id=repo, revision=revision, allow_patterns=allow_patterns or None, token=token or None)


def download_models(job: Job, token: str | None, download: Callable[[str, str | None, list[str] | None, str | None], None] = hub_download, attempts: int = 5, pause: Callable[[float], None] = time.sleep) -> None:
    """Fetch every model the job lists. Which files to fetch is Hartsy's decision; with no list the whole repository is fetched."""
    require_free_disk(WORK_ROOT, job.model_bytes, "model")
    for model in job.models:
        repo = model["repo"]
        patterns = model.get("allowPatterns")
        last_error: Exception | None = None
        for attempt in range(1, attempts + 1):
            try:
                download(repo, model.get("revision"), patterns if isinstance(patterns, list) else None, token)
                last_error = None
                break
            except Exception as error:  # the hub raises many types; each is retried the same way
                last_error = error
                log(f"model download attempt {attempt} of {attempts} for {repo} failed: {type(error).__name__}")
                if attempt < attempts:
                    pause(min(60, 5 * 2 ** (attempt - 1)))
        if last_error is not None:
            text = f"{type(last_error).__name__}: {last_error}"
            raise WorkerError(classify_error(text, "download_failed"), f"The model {repo} could not be downloaded", scrub(text)[-MAX_ERROR_DETAIL_CHARS:])


# ---------------------------------------------------------------------------------------------------------------------
# Talking to Hartsy.
# ---------------------------------------------------------------------------------------------------------------------

class Refused(RuntimeError):
    """Hartsy answered and said no. Retrying the same request will not change the answer."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


class HartsyClient:
    """The worker's side of the training callbacks. The token travels only in the Authorization header."""

    def __init__(self, base_url: str, training_id: str, token: str, allowed: set[str], session: requests.Session | None = None, pause: Callable[[float], None] = time.sleep):
        require_allowed(base_url, allowed, "Callback URL")
        self._root = f"{base_url.rstrip('/')}/api/training/worker/{urllib.parse.quote(require_identifier(training_id, 'training id'), safe='')}"
        self._session = session or requests.Session()
        self._headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
        self._pause = pause
        self.last_reached = time.monotonic()
        register_secret(token)

    def _call(self, method: str, path: str, payload: dict[str, Any] | None, attempts: int, timeout: float) -> dict[str, Any]:
        last_error: Exception | None = None
        for attempt in range(1, attempts + 1):
            try:
                response = self._session.request(method, f"{self._root}/{path}", headers=self._headers, data=None if payload is None else json.dumps(payload, allow_nan=False), timeout=timeout, allow_redirects=False)
                if 400 <= response.status_code < 500 and response.status_code not in {408, 429}:
                    raise Refused(response.status_code, scrub(response.text[:500]))
                if not 200 <= response.status_code < 300:
                    # A redirect or a proxy's error page is not Hartsy answering.
                    raise ConnectionError(f"unexpected status {response.status_code}")
                self.last_reached = time.monotonic()
                return response.json() if response.content else {}
            except Refused:
                raise
            except Exception as error:
                last_error = error
                if attempt < attempts:
                    self._pause(min(30, 2 ** attempt))
        raise ConnectionError(scrub(f"Hartsy could not be reached for {path}: {type(last_error).__name__}"))

    def unreachable_for(self) -> float:
        """Seconds since Hartsy last answered anything."""
        return time.monotonic() - self.last_reached

    def get_job(self) -> dict[str, Any]:
        return self._call("GET", "job", None, attempts=6, timeout=30)

    def progress(self, payload: dict[str, Any]) -> dict[str, Any]:
        """One try, short timeout: the next heartbeat is five seconds away."""
        return self._call("POST", "progress", payload, attempts=1, timeout=15)

    def trainer_exited(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._call("POST", "trainer-exited", payload, attempts=6, timeout=30)

    def request_file(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._call("POST", "file", payload, attempts=3, timeout=30)

    def complete(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._call("POST", "complete", payload, attempts=1, timeout=60)

    def failed(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._call("POST", "failed", payload, attempts=1, timeout=60)


# ---------------------------------------------------------------------------------------------------------------------
# Uploads: TUS, resumable, and a queue that is rebuilt from disk when the worker process restarts.
# ---------------------------------------------------------------------------------------------------------------------

def file_sha256(path: Path) -> str:
    """SHA-256 of a file, read in pieces."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tus_metadata(values: dict[str, str]) -> str:
    """Encode TUS Upload-Metadata."""
    return ",".join(f"{key} {base64.b64encode(value.encode('utf-8')).decode('ascii')}" for key, value in values.items() if value)


class UploadAborted(RuntimeError):
    """An upload was stopped on purpose, between two chunks."""


class TusUploader:
    """A small TUS 1.0 client. An interrupted upload continues from the offset storage reports."""

    def __init__(self, allowed: set[str], session: requests.Session | None = None, chunk_bytes: int = TUS_CHUNK_BYTES):
        self._allowed = allowed
        self._session = session or requests.Session()
        self._chunk_bytes = chunk_bytes

    def create(self, path: Path, slot: dict[str, Any], sha256: str, file_name: str | None = None) -> str:
        """Open an upload and return its URL."""
        file_name = file_name or path.name
        endpoint = require_allowed(str(slot["tusEndpoint"]), self._allowed, "Upload endpoint")
        register_secret(str(slot["uploadToken"]))
        metadata = tus_metadata({
            "filename": file_name,
            "filetype": mimetypes.guess_type(file_name)[0] or "application/octet-stream",
            "uploadToken": str(slot["uploadToken"]),
            "uploadId": str(slot["uploadId"]),
            "mediaType": str(slot.get("mediaType") or "TrainingArtifact"),
            "requestId": str(slot["uploadId"]),
            "hashSha256": sha256,
        })
        response = self._session.post(endpoint, headers={"Tus-Resumable": "1.0.0", "Upload-Length": str(path.stat().st_size), "Upload-Metadata": metadata}, timeout=60, allow_redirects=False)
        if response.status_code in {401, 403, 410, 413}:
            raise Refused(response.status_code, scrub(response.text[:300]))
        response.raise_for_status()
        location = response.headers.get("Location")
        if not location:
            raise RuntimeError("Storage did not return an upload location")
        return require_allowed(urllib.parse.urljoin(endpoint, location), self._allowed, "Upload location")

    def offset(self, location: str) -> int | None:
        """How many bytes storage holds for an upload, or None when it no longer knows the upload."""
        response = self._session.head(location, headers={"Tus-Resumable": "1.0.0"}, timeout=30, allow_redirects=False)
        if response.status_code in {404, 410}:
            return None
        if response.status_code != 200 or "Upload-Offset" not in response.headers:
            raise ConnectionError(f"storage did not report an offset ({response.status_code})")
        return int(response.headers["Upload-Offset"])

    def send(self, path: Path, location: str, offset: int, abort: threading.Event | None = None) -> None:
        """Send the rest of a file from an offset. Stops between chunks when asked to."""
        size = path.stat().st_size
        with path.open("rb") as stream:
            while offset < size:
                if abort is not None and abort.is_set():
                    raise UploadAborted("the upload was stopped")
                stream.seek(offset)
                chunk = stream.read(self._chunk_bytes)
                if not chunk:
                    raise FileNotFoundError(f"{path.name} is shorter than it was")
                response = self._session.patch(location, data=chunk, headers={"Tus-Resumable": "1.0.0", "Upload-Offset": str(offset), "Content-Type": "application/offset+octet-stream"}, timeout=(30, 600), allow_redirects=False)
                if response.status_code not in {200, 204} or "Upload-Offset" not in response.headers:
                    # Anything else, a redirect included, did not store the chunk. The next try asks storage where it is.
                    raise ConnectionError(f"storage did not take the chunk ({response.status_code})")
                offset = int(response.headers["Upload-Offset"])


@dataclass
class QueuedFile:
    """One file the run produced, and where its upload stands."""

    relative: str
    kind: str
    source: str
    step: int | None = None
    prompt: str | None = None
    size: int = 0
    sha256: str = ""
    artifact_id: str | None = None
    location: str | None = None
    outcome: str = "waiting"  # waiting | uploaded | not_saved | refused
    attempts: int = 0
    slot_refreshes: int = 0
    next_try: float = 0.0
    slot: dict[str, Any] | None = field(default=None, repr=False)

    def to_state(self) -> dict[str, Any]:
        return {key: getattr(self, key) for key in ("relative", "kind", "source", "step", "prompt", "size", "sha256", "artifact_id", "location", "outcome")}

    def to_manifest(self) -> dict[str, Any]:
        return {"path": self.relative, "kind": self.kind, "fileName": Path(self.relative).name, "size": self.size, "sha256": self.sha256, "step": self.step, "prompt": self.prompt, "artifactId": self.artifact_id, "outcome": self.outcome}


class UploadQueue:
    """Uploads files in the background, one at a time, and keeps trying while storage is unreachable.

    The queue's state is a file on the pod's disk. A worker process that restarts in the same pod reads it back and
    carries on. A pod that restarts has an empty disk: nothing here survives that, and nothing claims to.
    """

    def __init__(self, client: HartsyClient, uploader: TusUploader, state_path: Path, clock: Callable[[], float] = time.monotonic):
        self._client = client
        self._uploader = uploader
        self._state_path = state_path
        self._clock = clock
        self._lock = threading.Lock()
        self._files: dict[str, QueuedFile] = {}
        self._deadline: float | None = None
        self._stop = threading.Event()
        self._abort = threading.Event()
        # Held for the whole of one upload attempt, so closing the queue waits for the attempt in flight to stop.
        self._pump_lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._load()

    def _load(self) -> None:
        if not self._state_path.exists():
            return
        try:
            for raw in json.loads(self._state_path.read_text(encoding="utf-8")):
                entry = QueuedFile(**raw)
                if entry.outcome == "waiting" and not Path(entry.source).exists():
                    entry.outcome = "not_saved"
                self._files[entry.relative] = entry
        except (OSError, ValueError, TypeError):
            log("the saved upload queue could not be read; starting it empty")

    def _save(self) -> None:
        """Keep the queue on disk for a restarted worker process. A disk too full to write it does not stop the uploads."""
        try:
            temporary = self._state_path.with_suffix(".tmp")
            temporary.write_text(json.dumps([entry.to_state() for entry in self._files.values()]), encoding="utf-8")
            temporary.replace(self._state_path)
        except OSError as error:
            log(f"the upload queue could not be written to disk: {type(error).__name__}")

    def add(self, relative: str, kind: str, source: Path, step: int | None = None, prompt: str | None = None) -> bool:
        """Queue a finished file once. Returns whether it was new."""
        with self._lock:
            if relative in self._files:
                return False
            self._files[relative] = QueuedFile(relative=relative, kind=kind, source=str(source), step=step, prompt=prompt)
            self._save()
            return True

    def knows(self, relative: str) -> bool:
        with self._lock:
            return relative in self._files

    def counts(self) -> dict[str, int]:
        with self._lock:
            counts = {"waiting": 0, "uploaded": 0, "not_saved": 0, "refused": 0}
            for entry in self._files.values():
                counts[entry.outcome] += 1
            return counts

    def manifest(self) -> list[dict[str, Any]]:
        with self._lock:
            return [entry.to_manifest() for entry in self._files.values()]

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="uploads", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            if not self.pump():
                self._stop.wait(1)

    def pump(self) -> bool:
        """Work on the next file that is due. Returns whether anything was attempted."""
        with self._pump_lock:
            if self._abort.is_set():
                return False
            now = self._clock()
            with self._lock:
                entry = next((item for item in self._files.values() if item.outcome == "waiting" and item.next_try <= now), None)
            if entry is None:
                return False
            outcome, retry_at = "waiting", entry.next_try
            try:
                self._upload(entry)
                outcome = "uploaded"
                if Path(entry.source).parent.name == "staging":
                    Path(entry.source).unlink(missing_ok=True)
            except Refused as error:
                outcome = "refused"
                log(f"upload of {entry.relative} was refused ({error.status})")
            except FileNotFoundError:
                outcome = "not_saved"
                log(f"{entry.relative} is no longer on disk")
            except UploadAborted:
                pass
            except Exception as error:
                entry.attempts += 1
                retry_at = self._clock() + min(120, 5 * 2 ** min(entry.attempts, 5))
                log(f"upload of {entry.relative} failed (attempt {entry.attempts}): {type(error).__name__}")
            with self._lock:
                entry.outcome, entry.next_try = outcome, retry_at
                self._save()
            return True

    def _upload(self, entry: QueuedFile) -> None:
        path = Path(entry.source)
        if not entry.sha256:
            entry.size = path.stat().st_size
            entry.sha256 = file_sha256(path)
        if entry.slot is None:
            entry.slot = self._client.request_file({
                "path": entry.relative, "kind": entry.kind, "fileName": Path(entry.relative).name, "size": entry.size, "sha256": entry.sha256,
                "contentType": mimetypes.guess_type(entry.relative)[0] or "application/octet-stream", "step": entry.step, "prompt": entry.prompt,
            })
            entry.artifact_id = str(entry.slot.get("artifactId") or "") or None
        if entry.slot.get("alreadyStored"):
            return
        offset = self._uploader.offset(entry.location) if entry.location else None
        if offset is None:
            try:
                entry.location = self._uploader.create(path, entry.slot, entry.sha256, Path(entry.relative).name)
            except Refused as error:
                # An upload token is short-lived. When storage says it is no longer valid, ask Hartsy for a new one
                # on the next try; any other refusal is final.
                if error.status != 401 or entry.slot_refreshes >= 3:
                    raise
                entry.slot, entry.location = None, None
                entry.slot_refreshes += 1
                raise RuntimeError("the upload token expired") from error
            offset = 0
        self._uploader.send(path, entry.location, offset, self._abort)

    def drain(self, grace_seconds: float, sleep: Callable[[float], None] = time.sleep) -> None:
        """Wait until every file has settled. After the grace period, whatever is still waiting is reported as not saved."""
        deadline = self._clock() + grace_seconds
        while self.counts()["waiting"] > 0 and self._clock() < deadline:
            if self._thread is None:
                if not self.pump():
                    sleep(0.2)
            else:
                sleep(1)
        # Close the queue: the attempt in flight stops at its next chunk, and only once it has stopped is anything still
        # waiting written down as not saved. After this no file's outcome changes, so the report that follows is true.
        self._abort.set()
        self._stop.set()
        with self._pump_lock, self._lock:
            for entry in self._files.values():
                if entry.outcome == "waiting":
                    entry.outcome = "not_saved"
            self._save()

    def stop(self) -> None:
        self._abort.set()
        self._stop.set()


# ---------------------------------------------------------------------------------------------------------------------
# Reading what the trainer says.
# ---------------------------------------------------------------------------------------------------------------------

def classify_error(text: str, default: str = "unknown") -> str:
    """Name the kind of failure from the trainer's own words."""
    for name, pattern in ERROR_CLASSES:
        if pattern.search(text):
            return name
    return default


def extract_error(lines: list[str]) -> str:
    """The last Python traceback in the output, or failing that the last line that names an error."""
    start = max((index for index, line in enumerate(lines) if line.startswith("Traceback (most recent call last):")), default=-1)
    if start >= 0:
        text = "\n".join(lines[start:])
    else:
        text = next((line for line in reversed(lines) if ERROR_LINE.search(line)), lines[-1] if lines else "AI Toolkit exited without an error message")
    return scrub(text)[-MAX_ERROR_DETAIL_CHARS:]


class TrainerOutput:
    """Collects the trainer's stdout and stderr. Progress-bar redraws count as signs of life but are not kept."""

    def __init__(self, log_path: Path, clock: Callable[[], float] = time.monotonic):
        self._clock = clock
        self._lock = threading.Lock()
        self._lines: list[str] = []
        self._log_path = log_path
        self._log_bytes = 0
        self._log_full = False
        self.last_output = clock()
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text("", encoding="utf-8")

    def feed(self, stream) -> None:
        """Read a pipe to its end, splitting on both newlines and carriage returns."""
        pending = b""
        while True:
            chunk = stream.read1(65536) if hasattr(stream, "read1") else stream.read(65536)
            if not chunk:
                break
            pending += chunk
            parts = re.split(rb"[\r\n]", pending)
            pending = parts.pop()
            for part in parts:
                self._take(part)
        if pending:
            self._take(pending)
        stream.close()

    def _take(self, raw: bytes) -> None:
        """A reader that stops reading fills the pipe and freezes the trainer, so nothing a line does may stop it."""
        try:
            self.line(raw.decode("utf-8", errors="replace"))
        except Exception as error:
            print(f"[worker] a line of trainer output was dropped: {type(error).__name__}", flush=True)

    def line(self, text: str) -> None:
        """Take one line of trainer output."""
        clean = scrub(text.rstrip())
        if not clean.strip():
            return
        with self._lock:
            self.last_output = self._clock()
            if PROGRESS_BAR.search(clean):
                clean = AFTER_PROGRESS_BAR.sub("", clean).strip()
                if not clean or PROGRESS_BAR.search(clean) or not any(character.isalpha() for character in clean):
                    return
            self._lines.append(clean)
            del self._lines[:-2000]
            if not self._log_full:
                encoded = (clean + "\n").encode("utf-8")
                if self._log_bytes + len(encoded) > MAX_LOG_BYTES:
                    self._log_full = True
                    encoded = b"[log cut here: it reached its size limit]\n"
                try:
                    with self._log_path.open("ab") as output:
                        output.write(encoded)
                    self._log_bytes += len(encoded)
                except OSError:
                    self._log_full = True

    def tail(self, count: int = 20) -> list[str]:
        with self._lock:
            return list(self._lines[-count:])

    def lines(self) -> list[str]:
        with self._lock:
            return list(self._lines)


def trainer_environment(job: Job, source: dict[str, str] | None = None) -> dict[str, str]:
    """The trainer's environment: nothing that manages the pod, nothing that talks to Hartsy."""
    environment = {}
    for key, value in (source if source is not None else os.environ).items():
        if key.startswith(("RUNPOD_", "HARTSY_")) or SECRET_ENVIRONMENT.search(key):
            continue
        environment[key] = value
    token = (source if source is not None else os.environ).get("HF_TOKEN")
    if token and job.trainer_needs_hf_token:
        environment["HF_TOKEN"] = token
    if job.trainer_offline:
        environment["HF_HUB_OFFLINE"] = "1"
    return environment


def stop_process(process: subprocess.Popen) -> None:
    """Stop the trainer and everything it started. The trainer leads its own process group, so the group is signalled
    even when the trainer has already exited: a child it left behind would hold the GPU and the output pipes."""
    if os.name != "posix":
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        return
    stop_group(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        pass
    stop_group(process.pid, signal.SIGKILL)
    process.wait()


def stop_group(group_id: int, signal_number: int) -> None:
    """Signal a process group. One that is already gone is not an error."""
    try:
        os.killpg(group_id, signal_number)
    except (ProcessLookupError, PermissionError, OSError):
        pass


def stall_reason(job: Job, now: float, started: float, last_step: int, last_step_at: float, last_output: float) -> str | None:
    """Why the trainer counts as stalled, or None. A heartbeat proves the worker is alive, not that training moves, so
    only the trainer is looked at: how long since it started without a first step, how long since the step last moved,
    and how long since it printed anything at all."""
    quiet = now - max(last_output, last_step_at)
    if quiet > job.stall["silenceSeconds"]:
        return f"The trainer printed nothing and made no progress for {int(quiet // 60)} minutes"
    if last_step <= 0 and now - started > job.stall["startupSeconds"]:
        return f"The trainer did not reach its first step within {job.stall['startupSeconds'] // 60} minutes"
    if last_step > 0 and now - last_step_at > job.stall["stepSeconds"]:
        return f"The trainer did not finish a step for {int((now - last_step_at) // 60)} minutes"
    return None


# ---------------------------------------------------------------------------------------------------------------------
# Loss, samples and saves.
# ---------------------------------------------------------------------------------------------------------------------

def read_loss(loss_db: Path, after_step: int = -1, limit: int = 500) -> list[tuple[int, float]]:
    """Loss points after a step, from AI Toolkit's own logger database. Values that are not finite are left out."""
    if not loss_db.exists():
        return []
    try:
        connection = sqlite3.connect(f"file:{loss_db}?mode=ro", uri=True, timeout=2)
        try:
            key = connection.execute("SELECT key FROM metric_keys WHERE lower(key) LIKE '%loss%' ORDER BY CASE WHEN key = 'loss' THEN 0 ELSE 1 END, key LIMIT 1").fetchone()
            if not key:
                return []
            rows = connection.execute("SELECT step, COALESCE(value_real, CAST(value_text AS REAL)) FROM metrics WHERE key = ? AND step > ? ORDER BY step LIMIT ?", (key[0], after_step, limit)).fetchall()
            return [(int(step), float(value)) for step, value in rows if value is not None and math.isfinite(float(value))]
        finally:
            connection.close()
    except (sqlite3.Error, ValueError, TypeError):
        return []


def thin(points: list[tuple[int, float]], limit: int = 2000) -> list[list[float]]:
    """Keep at most `limit` evenly spaced points, always including the last."""
    if len(points) <= limit:
        return [[step, value] for step, value in points]
    stride = math.ceil(len(points) / limit)
    kept = points[::stride]
    if kept[-1] != points[-1]:
        kept.append(points[-1])
    return [[step, value] for step, value in kept]


def is_settled(path: Path, sizes: dict[Path, int], minimum_age: float, now: float | None = None) -> bool:
    """A file the trainer has finished writing: its size did not change since the last look and it is not brand new."""
    try:
        status = path.stat()
    except OSError:
        return False
    previous = sizes.get(path)
    sizes[path] = status.st_size
    return previous == status.st_size and status.st_size > 0 and (now if now is not None else time.time()) - status.st_mtime >= minimum_age


def is_whole_safetensors(path: Path) -> bool:
    """Whether a .safetensors file is as long as its own header says. A trainer killed while saving leaves one that is not."""
    try:
        size = path.stat().st_size
        with path.open("rb") as stream:
            header_length = int.from_bytes(stream.read(8), "little")
            if header_length <= 0 or header_length > 100 * 1024 * 1024 or 8 + header_length > size:
                return False
            header = json.loads(stream.read(header_length))
        ends = [tensor["data_offsets"][1] for name, tensor in header.items() if name != "__metadata__" and isinstance(tensor, dict) and "data_offsets" in tensor]
        return size >= 8 + header_length + (max(ends) if ends else 0)
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        return False


def stage(path: Path, staging: Path) -> Path:
    """Keep a save from being deleted by the trainer's own clean-up while it uploads. A hard link costs no disk."""
    staging.mkdir(parents=True, exist_ok=True)
    target = staging / path.name
    if not target.exists():
        try:
            os.link(path, target)
        except OSError:
            shutil.copy2(path, target)
    return target


class OutputScanner:
    """Finds the samples and saves a run has written and queues each one once."""

    def __init__(self, job: Job, output_dir: Path, queue: UploadQueue, staging: Path):
        self._job = job
        self._output_dir = output_dir
        self._queue = queue
        self._staging = staging
        self._sizes: dict[Path, int] = {}
        # A save is "<run name>_<step, nine digits>.safetensors". Matching the run's own name first means a run whose
        # name ends in digits does not have its finished model mistaken for a save.
        self._save_name = re.compile(rf"^{re.escape(job.run_name)}_(\d{{9}})\.safetensors$", re.IGNORECASE)

    def _step_of(self, name: str) -> int | None:
        """The step a save was made at, or None for the finished model."""
        if name.lower() == f"{self._job.run_name}.safetensors".lower():
            return None
        match = self._save_name.match(name) or CHECKPOINT_NAME.search(name)
        return int(match.group(1)) if match else None

    def scan(self, final: bool = False) -> None:
        """Queue what is ready. On the final pass nothing more will be written, so everything present is ready."""
        self._samples(final)
        self._saves(final)

    def _samples(self, final: bool) -> None:
        root = self._output_dir / "samples"
        if not root.exists():
            return
        for path in sorted(root.iterdir()):
            relative = f"samples/{path.name}"
            if not path.is_file() or path.is_symlink() or path.name.startswith(".") or path.suffix.lower() not in SAMPLE_EXTENSIONS or self._queue.knows(relative):
                continue
            if not final and not is_settled(path, self._sizes, minimum_age=2):
                continue
            match = SAMPLE_NAME.match(path.name)
            step = int(match.group(1)) if match else None
            index = int(match.group(2)) if match else None
            prompt = self._job.sample_prompts[index] if index is not None and index < len(self._job.sample_prompts) else None
            self._queue.add(relative, "sample", path, step=step, prompt=prompt or None)

    def _saves(self, final: bool) -> None:
        if not self._output_dir.exists():
            return
        for path in sorted(self._output_dir.iterdir()):
            if not path.is_file() or path.is_symlink() or path.name.startswith(".") or path.suffix.lower() != ".safetensors":
                continue
            step = self._step_of(path.name)
            if step is None and not final:
                continue  # the finished model is only taken once the trainer has exited
            relative = f"{'checkpoints' if step is not None else 'model'}/{path.name}"
            if self._queue.knows(relative):
                continue
            if not final:
                if not is_settled(path, self._sizes, minimum_age=5):
                    continue
                # A save about to be written needs room. On the last pass nothing more is written, and a link needs none.
                require_free_disk(WORK_ROOT, 64 * 1024**2, "next save")
            if not is_whole_safetensors(path):
                if final:
                    log(f"{path.name} is incomplete and was not uploaded")
                continue
            self._queue.add(relative, "checkpoint" if step is not None else "weights", stage(path, self._staging), step=step)

    def final_weights(self) -> list[Path]:
        """The finished model files: saves in the output folder whose names carry no step."""
        if not self._output_dir.exists():
            return []
        return [path for path in sorted(self._output_dir.iterdir()) if path.is_file() and path.suffix.lower() == ".safetensors" and not path.name.startswith(".") and self._step_of(path.name) is None and is_whole_safetensors(path)]


# ---------------------------------------------------------------------------------------------------------------------
# The run.
# ---------------------------------------------------------------------------------------------------------------------

@dataclass
class Status:
    """What the heartbeat reports. Written by the run, read by the heartbeat thread."""

    phase: str = "starting"
    message: str = "The worker is starting"
    step: int = 0
    total_steps: int = 0
    loss: float | None = None
    eta_seconds: int | None = None
    new_loss: list[tuple[int, float]] = field(default_factory=list)


class Heartbeat:
    """Tells Hartsy every five seconds what the run is doing, in every phase, and listens for a cancel."""

    def __init__(self, client: HartsyClient, status: Status, queue: UploadQueue | None, output: Callable[[], list[str]], gpu: str, interval: float = 5):
        self._client = client
        self._status = status
        self._queue = queue
        self._output = output
        self._gpu = gpu
        self._interval = interval
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self.cancelled = threading.Event()
        self._refusals = 0
        self._thread = threading.Thread(target=self._run, name="heartbeat", daemon=True)

    def set(self, **changes: Any) -> None:
        with self._lock:
            for key, value in changes.items():
                setattr(self._status, key, value)

    def add_loss(self, points: list[tuple[int, float]]) -> None:
        with self._lock:
            self._status.new_loss.extend(points)
            del self._status.new_loss[:-500]

    def attach(self, queue: UploadQueue, output: Callable[[], list[str]]) -> None:
        self._queue = queue
        self._output = output

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        while not self._stop.is_set():
            self.beat()
            self._stop.wait(self._interval)

    def beat(self) -> None:
        """Send one progress report. A failure is not an error: the next beat is seconds away."""
        with self._lock:
            status = self._status
            points = list(status.new_loss)
            payload = {
                "phase": status.phase,
                "message": status.message,
                "progress": min(99, max(1, round(status.step / status.total_steps * 100))) if status.total_steps > 0 and status.step > 0 else 0,
                "step": status.step or None,
                "totalSteps": status.total_steps or None,
                "loss": status.loss if status.loss is not None and math.isfinite(status.loss) else None,
                "lossPoints": [[step, value] for step, value in points],
                "etaSeconds": status.eta_seconds,
                "gpu": self._gpu,
                "logsTail": self._output(),
                "files": self._queue.counts() if self._queue else None,
            }
        try:
            reply = self._client.progress(payload)
        except Refused:
            # Hartsy answered and does not know this run any more: its token is dead or the run is gone. Three in a row
            # is not a blip, and a run nobody will accept is stopped.
            self._refusals += 1
            if self._refusals >= 3:
                self.cancelled.set()
            return
        except Exception:
            return
        self._refusals = 0
        if points:
            with self._lock:
                # By step, not by count: points added while the report was on its way are kept.
                self._status.new_loss = [point for point in self._status.new_loss if point[0] > points[-1][0]]
        if reply.get("cancel"):
            self.cancelled.set()


def gpu_name() -> str:
    """The card the pod was given, as the driver names it."""
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True, timeout=10)
        return result.stdout.strip().splitlines()[0] if result.returncode == 0 and result.stdout.strip() else "unknown"
    except (OSError, subprocess.TimeoutExpired, IndexError):
        return "unknown"


def remove_own_pod() -> bool:
    """Last resort when Hartsy cannot be reached: the pod removes itself so it stops billing.

    Uses the key RunPod places in the pod. That key is read here and nowhere else, is never logged, and is never given
    to the trainer. Turned off by AITK_SELF_REMOVE=0.
    """
    if os.getenv("AITK_SELF_REMOVE", "1") != "1":
        return False
    pod_id, key = os.getenv("RUNPOD_POD_ID"), os.getenv("RUNPOD_API_KEY")
    if not pod_id or not key or not SAFE_IDENTIFIER.fullmatch(pod_id):
        return False
    register_secret(key)
    try:
        response = requests.delete(f"https://api.runpod.io/v2/pods/{pod_id}", headers={"Authorization": f"Bearer {key}"}, timeout=30)
        log(f"asked RunPod to remove this pod: {response.status_code}")
        return response.status_code < 300
    except requests.RequestException as error:
        log(f"could not ask RunPod to remove this pod: {type(error).__name__}")
        return False


class Run:
    """One training, from the job to the last report."""

    def __init__(self, client: HartsyClient, origins: dict[str, set[str]], uploader: TusUploader | None = None, sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic, download: Callable[..., None] = hub_download, heartbeat_interval: float = 5):
        self.client = client
        self.origins = origins
        self.uploader = uploader or TusUploader(origins["upload"])
        self.sleep = sleep
        self.clock = clock
        self.download = download
        self.status = Status()
        self.heartbeat = Heartbeat(client, self.status, None, lambda: [], gpu_name(), heartbeat_interval)
        self.queue: UploadQueue | None = None
        self.state_path = WORK_ROOT / "run-state.json"

    # -- state that lets a restarted worker process know what happened before it -------------------------------------

    def _write_state(self, **values: Any) -> None:
        state = self._read_state()
        state.update(values)
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.state_path.with_suffix(".tmp")
            temporary.write_text(json.dumps(state), encoding="utf-8")
            temporary.replace(self.state_path)
        except OSError as error:
            log(f"the run's state could not be written to disk: {type(error).__name__}")

    def _read_state(self) -> dict[str, Any]:
        try:
            return json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    # -- the run ------------------------------------------------------------------------------------------------------

    def execute(self) -> str:
        """Run the training and report its end. Returns "completed", "failed" or "cancelled"."""
        self.heartbeat.start()
        job: Job | None = None
        try:
            job = parse_job(self.client.get_job())
            validate_installed_revision()
            self.status.total_steps = job.total_steps
            output_dir = (OUTPUT_ROOT / job.run_name).resolve()
            WORK_ROOT.mkdir(parents=True, exist_ok=True)
            self.queue = UploadQueue(self.client, self.uploader, WORK_ROOT / "upload-state.json", self.clock)
            self.queue.start()
            scanner = OutputScanner(job, output_dir, self.queue, WORK_ROOT / "staging")

            if self._read_state().get("trainerStarted"):
                return self._recover(job, scanner)

            reset_directory(OUTPUT_ROOT)
            self.heartbeat.set(phase="downloading_dataset", message="Downloading the dataset")
            prepare_dataset(job, self.origins["dataset"])
            if self.heartbeat.cancelled.is_set():
                return "cancelled"
            self._download_models(job)
            if self.heartbeat.cancelled.is_set():
                return "cancelled"
            return self._train(job, output_dir, scanner)
        except WorkerError as error:
            return self._report_failure(error.error_class, str(error), error.detail, None)
        except Refused as error:
            log(f"Hartsy refused the worker ({error.status}); nothing more to do")
            return "failed"
        except Exception as error:  # anything unexpected is still reported, never swallowed
            return self._report_failure("unknown", f"The worker failed: {type(error).__name__}", scrub(str(error))[-MAX_ERROR_DETAIL_CHARS:], None)
        finally:
            self.heartbeat.stop()
            if self.queue:
                self.queue.stop()

    def _download_models(self, job: Job) -> None:
        cache = Path(os.getenv("HF_HOME", str(WORK_ROOT / "hf-cache")))
        stop = threading.Event()

        def report() -> None:
            total = job.model_bytes
            while not stop.wait(5):
                done = directory_bytes(cache)
                text = f"Downloading the model, {done / 1024**3:.0f} of {total / 1024**3:.0f} GB" if total > 0 else f"Downloading the model, {done / 1024**3:.0f} GB so far"
                self.heartbeat.set(phase="downloading_model", message=text)

        self.heartbeat.set(phase="downloading_model", message="Downloading the model")
        reporter = threading.Thread(target=report, name="model-progress", daemon=True)
        reporter.start()
        try:
            download_models(job, os.getenv("HF_TOKEN"), self.download, pause=self.sleep)
        finally:
            stop.set()
            reporter.join(timeout=10)

    def _train(self, job: Job, output_dir: Path, scanner: OutputScanner) -> str:
        config_path = WORK_ROOT / f"{job.session_id}.yaml"
        config_path.write_text(job.config_yaml, encoding="utf-8")
        output = TrainerOutput(WORK_ROOT / "training-log.txt", self.clock)
        self.heartbeat.attach(self.queue, lambda: output.tail(20))
        command = [os.getenv("AI_TOOLKIT_PYTHON", sys.executable), str(TOOLKIT_ROOT / "run.py"), str(config_path)]
        process = subprocess.Popen(command, cwd=TOOLKIT_ROOT if TOOLKIT_ROOT.exists() else None, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=trainer_environment(job), start_new_session=os.name == "posix")
        self._write_state(trainerStarted=True, trainerGroup=process.pid if os.name == "posix" else None)
        readers = [threading.Thread(target=output.feed, args=(stream,), daemon=True) for stream in (process.stdout, process.stderr)]
        for reader in readers:
            reader.start()

        started = self.clock()
        last_step, last_step_at, last_loss = 0, started, None
        all_loss: list[tuple[int, float]] = []
        stalled: str | None = None
        self.heartbeat.set(phase="loading", message="AI Toolkit is loading the model and dataset")
        try:
            while process.poll() is None:
                now = self.clock()
                points = read_loss(output_dir / "loss_log.db", after_step=all_loss[-1][0] if all_loss else -1)
                if points:
                    all_loss.extend(points)
                    self.heartbeat.add_loss(points)
                    last_loss = points[-1][1]
                    if points[-1][0] > last_step:
                        last_step, last_step_at = points[-1][0], now
                    eta = round((now - started) / last_step * max(job.total_steps - last_step, 0)) if last_step > 0 and job.total_steps > 0 else None
                    self.heartbeat.set(phase="training", message=f"Training, step {last_step:,} of {job.total_steps:,}", step=last_step, loss=last_loss, eta_seconds=eta)
                scanner.scan()
                if self.heartbeat.cancelled.is_set():
                    stop_process(process)
                    break
                stalled = stall_reason(job, now, started, last_step, last_step_at, output.last_output)
                if stalled:
                    stop_process(process)
                    break
                if self.client.unreachable_for() > job.orphan_seconds:
                    stalled = "Hartsy could not be reached for too long"
                    stop_process(process)
                    break
                self.sleep(2)
        except WorkerError as error:
            stop_process(process)
            for reader in readers:
                reader.join(timeout=5)
            self._write_state(trainerExit=1)
            return self._finish(job, scanner, output, ok=False, exit_code=1, error_class=error.error_class, error=str(error), detail=error.detail, loss=all_loss, last_step=last_step)
        finally:
            stop_process(process)
        for reader in readers:
            reader.join(timeout=10)

        exit_code = process.returncode if process.returncode is not None else 1
        self._write_state(trainerExit=exit_code)
        all_loss.extend(read_loss(output_dir / "loss_log.db", after_step=all_loss[-1][0] if all_loss else -1, limit=100000))
        if all_loss:
            last_step = max(last_step, all_loss[-1][0])
        if self.heartbeat.cancelled.is_set():
            self.queue.drain(0, self.sleep)
            log("the run was cancelled")
            return "cancelled"
        if stalled:
            return self._finish(job, scanner, output, ok=False, exit_code=exit_code, error_class="stalled", error=stalled, detail=extract_error(output.lines()), loss=all_loss, last_step=last_step)
        if exit_code != 0:
            detail = extract_error(output.lines())
            return self._finish(job, scanner, output, ok=False, exit_code=exit_code, error_class=classify_error(detail), error=f"AI Toolkit stopped with exit code {exit_code}", detail=detail, loss=all_loss, last_step=last_step)
        if not scanner.final_weights():
            return self._finish(job, scanner, output, ok=False, exit_code=0, error_class="no_model", error="AI Toolkit finished without writing a model file", detail=None, loss=all_loss, last_step=last_step)
        return self._finish(job, scanner, output, ok=True, exit_code=0, error_class=None, error=None, detail=None, loss=all_loss, last_step=last_step)

    def _finish(self, job: Job, scanner: OutputScanner, output: TrainerOutput | None, ok: bool, exit_code: int, error_class: str | None, error: str | None, detail: str | None, loss: list[tuple[int, float]], last_step: int) -> str:
        """The trainer has stopped. Say so at once, upload everything that is left, and only then send the final report.
        A failed run uploads its saves, samples and log too, so they are not lost with the pod."""
        final_loss = loss[-1][1] if loss else None
        self.heartbeat.set(phase="saving", message="Saving the run's files", step=last_step, loss=final_loss, eta_seconds=None)
        try:
            self.client.trainer_exited({"ok": ok, "exitCode": exit_code, "errorClass": error_class, "error": error, "step": last_step or None, "totalSteps": job.total_steps or None, "finalLoss": final_loss})
        except Exception as report_error:
            log(f"could not tell Hartsy the trainer stopped: {type(report_error).__name__}")

        try:
            scanner.scan(final=True)
        except WorkerError as scan_error:
            log(f"final scan stopped early: {scan_error}")
        config_path = WORK_ROOT / f"{job.session_id}.yaml"
        if config_path.exists():
            self.queue.add("config/config.yaml", "config", config_path)
        log_path = WORK_ROOT / "training-log.txt"
        if log_path.exists() and log_path.stat().st_size > 0:
            self.queue.add("log/training-log.txt", "log", log_path)
        self.queue.drain(job.upload_grace_seconds, self.sleep)

        files = self.queue.manifest()
        if ok:
            payload = {"finalLoss": final_loss, "totalSteps": last_step or job.total_steps or None, "aiToolkitRevision": EXPECTED_REVISION, "files": files, "lossPoints": thin(loss)}
            return "completed" if self._deliver(self.client.complete, payload) else "failed"
        return self._report_failure(error_class or "unknown", error or "The training failed", detail, exit_code, files, last_step, thin(loss))

    def _recover(self, job: Job, scanner: OutputScanner) -> str:
        """This worker process started in a pod where a trainer had already been started, so the earlier process died.
        Training is not started again. Whatever is still on the disk is uploaded and the run is reported."""
        log("an earlier worker process had started the trainer; uploading what is on disk")
        group = self._read_state().get("trainerGroup")
        if isinstance(group, int) and os.name == "posix":
            # The trainer was started in its own group and may have outlived the worker that started it.
            stop_group(group, signal.SIGTERM)
            self.sleep(5)
            stop_group(group, signal.SIGKILL)
        exit_code = self._read_state().get("trainerExit")
        output_dir = (OUTPUT_ROOT / job.run_name).resolve()
        loss = read_loss(output_dir / "loss_log.db", limit=100000)
        last_step = loss[-1][0] if loss else 0
        ok = exit_code == 0 and bool(scanner.final_weights())
        return self._finish(job, scanner, None, ok=ok, exit_code=exit_code if isinstance(exit_code, int) else 1, error_class=None if ok else "worker_restarted", error=None if ok else "The worker restarted while the trainer was running", detail=None, loss=loss, last_step=last_step)

    def _report_failure(self, error_class: str, error: str, detail: str | None, exit_code: int | None, files: list[dict[str, Any]] | None = None, last_step: int = 0, loss: list[list[float]] | None = None) -> str:
        if files is None and self.queue is not None:
            self.queue.drain(0, self.sleep)
            files = self.queue.manifest()
        payload = {"errorClass": error_class, "error": scrub(error), "detail": scrub(detail) if detail else None, "exitCode": exit_code, "step": last_step or None, "files": files or [], "lossPoints": loss or []}
        log(f"the run failed: {error_class}: {error}")
        self._deliver(self.client.failed, payload)
        return "failed"

    def _deliver(self, call: Callable[[dict[str, Any]], dict[str, Any]], payload: dict[str, Any], give_up_after: float = 600) -> bool:
        """Send a final report until Hartsy takes it. After ten minutes without an answer the pod removes itself."""
        started = self.clock()
        while True:
            try:
                call(payload)
                return True
            except Refused as error:
                log(f"Hartsy did not accept the final report ({error.status})")
                return False
            except Exception:
                if self.clock() - started > give_up_after:
                    log("Hartsy could not be reached with the final report")
                    remove_own_pod()
                    return False
                self.sleep(10)


def main() -> int:
    """Read the pod's three values, run the training, then wait to be removed."""
    base_url = os.getenv("HARTSY_CALLBACK_URL", "").strip()
    training_id = os.getenv("HARTSY_TRAINING_ID", "").strip()
    token = os.getenv("HARTSY_WORKER_TOKEN", "").strip()
    register_secret(token)
    register_secret(os.getenv("HF_TOKEN"))
    register_secret(os.getenv("RUNPOD_API_KEY"))
    if not base_url or not training_id or not token:
        log("HARTSY_CALLBACK_URL, HARTSY_TRAINING_ID and HARTSY_WORKER_TOKEN are required")
        remove_own_pod()
        return EXIT_COULD_NOT_START
    try:
        origins = load_origins()
        client = HartsyClient(base_url, training_id, token, origins["callback"])
    except (ValueError, RuntimeError, OSError) as error:
        log(f"the worker cannot start: {error}")
        remove_own_pod()
        return EXIT_COULD_NOT_START
    try:
        outcome = Run(client, origins).execute()
    except BaseException as error:  # the last resort: a run never ends without a word
        log(f"the worker stopped unexpectedly: {type(error).__name__}")
        try:
            client.failed({"errorClass": "unknown", "error": "The worker stopped unexpectedly", "detail": scrub(f"{type(error).__name__}: {error}")[-MAX_ERROR_DETAIL_CHARS:], "exitCode": None, "step": None, "files": [], "lossPoints": []})
        except Exception:
            pass
        remove_own_pod()
        return EXIT_FAILED
    log(f"the run ended: {outcome}. Waiting for Hartsy to remove the pod")
    # Hartsy removes the pod once it has the final report. If that never happens the pod removes itself.
    waited = 0
    while waited < 900:
        time.sleep(30)
        waited += 30
    remove_own_pod()
    return EXIT_COMPLETED if outcome == "completed" else EXIT_FAILED


if __name__ == "__main__":
    sys.exit(main())
