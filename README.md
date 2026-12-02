# Hartsy AI Toolkit worker

The image HartsyWeb runs for an AI Toolkit training. One RunPod pod runs one training and is then removed.

The worker asks Hartsy for its job, downloads the dataset and the model, runs the unmodified AI Toolkit `run.py`, and sends every file the run writes straight to Hartsy's storage as it appears. It reports to Hartsy directly. It uses no network volume and no RunPod Serverless job; nothing depends on RunPod keeping a record of the run.

Both the image and each job must match `AIToolkitCatalog.UpstreamRevision`. A mismatch is refused before the trainer starts.

## What the pod is given

HartsyWeb creates the pod with these environment values:

| Name | What it is |
|---|---|
| `HARTSY_CALLBACK_URL` | Hartsy's origin, for example `https://hartsy.ai`. Must be HTTPS and listed in `origins.json`. |
| `HARTSY_TRAINING_ID` | The training's id. |
| `HARTSY_WORKER_TOKEN` | The token for this one training. Sent only as `Authorization: Bearer`, never in a URL, and removed from every log line. |
| `HF_TOKEN` | Used to download gated models. Passed to the trainer unless the job sets `trainerNeedsHfToken` to false. |

RunPod itself adds `RUNPOD_POD_ID` and `RUNPOD_API_KEY`. The worker uses them for one thing: removing its own pod when Hartsy cannot be reached. They are never passed to the trainer and never logged. Set `AITK_SELF_REMOVE=0` to turn that off.

`origins.json` is part of the image. It lists the only origins the worker will call back to, upload to, and download datasets from. A pod setting cannot change it.

Optional limits: `AITK_MAX_ARCHIVE_BYTES`, `AITK_MAX_EXTRACTED_BYTES`, `AITK_MAX_DATASET_ARCHIVES`, `AITK_WORK_ROOT`, `AI_TOOLKIT_PYTHON`.

The model cache is on the pod's own disk (`HF_HOME=/workspace/hf-cache`). Size the pod's container disk for the model, the dataset and the run's saves.

## Contract version 3

All paths are under `{HARTSY_CALLBACK_URL}/api/training/worker/{HARTSY_TRAINING_ID}/`. Every request carries `Authorization: Bearer {HARTSY_WORKER_TOKEN}`. A 4xx answer (other than 408 and 429) is final and is not retried.

### `GET job`

```json
{
  "contractVersion": 3,
  "sessionId": "aitk-71",
  "aiToolkitRevision": "89680b0e84a6aa0540d44b93025056b128369e54",
  "configYaml": "config:\n  name: example\n  process: [...]",
  "datasetUrls": ["https://storage.hartsy.ai/…/dataset.zip"],
  "models": [{ "repo": "krea/Krea-2-Turbo", "revision": null, "allowPatterns": null }],
  "samplePrompts": ["a red fox"],
  "trainerOffline": false,
  "trainerNeedsHfToken": true,
  "disk": { "datasetBytes": 0, "modelBytes": 0, "checkpointBytes": 0 },
  "stall": { "startupSeconds": 3600, "stepSeconds": 3600, "silenceSeconds": 1200 },
  "uploadGraceSeconds": 3600,
  "orphanSeconds": 3600
}
```

- `models[].allowPatterns`: the files to fetch. With none, the whole repository is fetched. The worker never decides on its own to skip a file.
- `samplePrompts`: optional; otherwise read from the config's `sample.prompts`.
- `disk`: checked against free space before the dataset and the model are downloaded.
- `stall`: how long the trainer may go without a first step, without finishing a step, and without printing anything at all.
- `orphanSeconds`: how long training continues while Hartsy is unreachable.

The config is validated before anything is downloaded.

### `POST progress` (every 5 seconds, in every phase)

```json
{
  "phase": "starting | downloading_dataset | downloading_model | loading | training | saving",
  "message": "Training, step 250 of 1,500",
  "progress": 17,
  "step": 250,
  "totalSteps": 1500,
  "loss": 0.1842,
  "lossPoints": [[249, 0.19], [250, 0.1842]],
  "etaSeconds": 840,
  "gpu": "NVIDIA A40, 46068 MiB",
  "logsTail": ["…"],
  "files": { "waiting": 1, "uploaded": 4, "not_saved": 0, "refused": 0 }
}
```

`files` is `null` until the trainer starts. `lossPoints` are the points since the last report Hartsy accepted. A loss that is not a finite number is left out. Reply: `{ "cancel": true }` stops the trainer and everything it started. Three refusals (4xx) in a row do the same: Hartsy no longer knows the run.

### `POST file` (before each upload)

```json
{ "path": "samples/1796017645611__000000250_1.jpg", "kind": "sample", "fileName": "…", "size": 123, "sha256": "…", "contentType": "image/jpeg", "step": 250, "prompt": "a blue bird" }
```

Reply:

```json
{ "artifactId": "…", "uploadId": "…", "uploadToken": "…", "tusEndpoint": "https://storage.hartsy.ai/api/tus/uploads", "mediaType": "TrainingArtifact", "alreadyStored": false }
```

The worker then uploads with TUS 1.0. `uploadToken`, `uploadId`, `mediaType`, `requestId` (the same value as `uploadId`), `filename`, `filetype` and `hashSha256` travel in `Upload-Metadata`. `fileName` and `filename` are always the last part of `path`, whatever the file is called on the pod. An upload that is cut off continues from the offset storage reports. If storage says the token has expired, the worker asks for a new slot. The same `path` always asks for the same file.

| `kind` | `path` | What it is |
|---|---|---|
| `sample` | `samples/<file>` | A sample image, video or audio file. `step` and the prompt come from the file name `<ms>__<step>_<prompt index>.<ext>`. |
| `checkpoint` | `checkpoints/<name>_<step>.safetensors` | A save made part-way through. Uploaded as soon as the trainer has finished writing it. |
| `weights` | `model/<name>.safetensors` | The finished model. Taken only after the trainer has exited. |
| `config` | `config/config.yaml` | The config the run used. |
| `log` | `log/training-log.txt` | The whole trainer output with progress-bar redraws removed, up to 5 MB. |

A save is never relabelled as the finished model. `optimizer.pt`, other pickles and hidden files are never uploaded, and neither is a `.safetensors` file that is shorter than its own header says (a save the trainer was killed while writing).

### `POST trainer-exited` (the moment the trainer stops, before the remaining uploads)

```json
{ "ok": true, "exitCode": 0, "errorClass": null, "error": null, "step": 1500, "totalSteps": 1500, "finalLoss": 0.1842 }
```

### `POST complete` (after every upload has settled)

```json
{
  "finalLoss": 0.1842,
  "totalSteps": 1500,
  "aiToolkitRevision": "89680b0e84a6aa0540d44b93025056b128369e54",
  "lossPoints": [[1, 0.9], [1500, 0.1842]],
  "files": [{ "path": "model/example.safetensors", "kind": "weights", "fileName": "example.safetensors", "size": 1, "sha256": "…", "step": null, "prompt": null, "artifactId": "…", "outcome": "uploaded" }]
}
```

`outcome` is `uploaded`, `not_saved` (still not uploaded when the grace period ended, or no longer on disk) or `refused` (Hartsy or storage said no).

### `POST failed` (after every upload has settled)

```json
{ "errorClass": "out_of_memory", "error": "AI Toolkit stopped with exit code 1", "detail": "Traceback (most recent call last): …", "exitCode": 1, "step": 45, "lossPoints": [], "files": [] }
```

`errorClass` is one of `out_of_memory`, `gated_model`, `download_failed`, `disk_full`, `bad_config`, `stalled`, `no_model`, `worker_restarted`, `unknown`. `detail` is the trainer's last Python traceback, at most 4 KB, with secrets removed. A failed run uploads its saves, samples and log before it sends this.

## What survives what

- **The worker process restarts in the same pod.** The worker exits 0 (completed), 10 (failed or cancelled) or 11 (could not start); anything else, Python's own 1 included, is a crash, and `entrypoint.py` starts it once more. It does not train again: it uploads what is on the pod's disk and reports the run.
- **The pod restarts or is lost.** The container disk is wiped. Anything not yet uploaded is gone. Files are uploaded as soon as they are complete to keep that small, and each file is registered with Hartsy before its upload starts, so Hartsy knows which files it never received.
- **Storage is unreachable.** Uploads keep retrying during training and for `uploadGraceSeconds` after the trainer exits. What is still waiting then is reported `not_saved`.
- **Hartsy is unreachable.** Training continues for `orphanSeconds`. A final report is retried for ten minutes; after that the pod removes itself.

## Safety

- Dataset downloads and every redirect must use an origin in `origins.json`. A job is capped at 8 archives, 4 GiB compressed and 8 GiB extracted by default.
- ZIP path traversal, symbolic links, duplicate paths, unsafe identifiers, and dataset or output paths outside the worker's own folders are refused.
- The trainer's environment has no RunPod key, no worker token, and nothing else whose name contains KEY, TOKEN, SECRET or PASSWORD.
- The base image, the AI Toolkit commit and the worker's dependencies are pinned. The installed revision is checked at start.

## Build and publish

The `Build and publish worker image` workflow tests and builds every pull request. A push to `main`, or a manual dispatch, publishes:

```text
docker.io/kalebbroo/runpod-serverless-aitoolkit:latest
docker.io/kalebbroo/runpod-serverless-aitoolkit:sha-<full-git-commit>
```

It needs the repository secret `DOCKERHUB_TOKEN`. HartsyWeb pins the immutable `sha-` tag.

## Test locally

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m py_compile worker.py entrypoint.py tests/test_worker.py
docker build --check .
```

The tests run whole trainings against a stand-in trainer, a stand-in Hartsy and a stand-in storage server: a finished run, a failed run that still uploads its saves, a cancelled run, a stalled trainer, a restarted worker process, interrupted and resumed uploads, storage outages, expired upload tokens, and the trainer's environment.
