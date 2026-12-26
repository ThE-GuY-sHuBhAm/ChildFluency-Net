# Vaani · Stuttering detection and speech review

[Live demo](https://vaani-web-3050.onrender.com/) · [Setup](#local-setup) · [HTTP API](#http-api) · [Research findings](RESEARCH.md) · [v1.1 release notes](CHANGELOG.md)

Vaani is a stuttering detection research platform. Its long-term goal is to help speech-language clinicians locate possible moments of stuttering in a child’s speech.

**Vaani Web v1.1** uses M9 Guarded to highlight four-second clips with possible signs of stuttering. It marks uncertain results separately. Listeners can replay clips, compare overlapping sections, add listening notes in Research and download a Personal PDF or a Research CSV. The model cannot reliably count or classify individual stutters.

> **Research use only.** Highlights are approximate. Vaani can flag ordinary pauses and miss moments of stuttering. It cannot diagnose stuttering or measure its severity. It provides no treatment or cure.
>
> **Public demo · Adults only.** Audio is sent to a hosted server for analysis. Use only adult recordings with the speaker's permission. Do not upload children's voices or sensitive information.

![Vaani v1.1 running locally in the public demo configuration, with audio selection and a four-second listening guide](docs/images/vaani-v11.png)

[Mobile view](docs/images/vaani-mobile-v11.png) · [Browser source](frontend/) · [Inference service](src/api/) · [Training pipeline](src/models/)

## What v1.1 includes

| Component | Release status |
| --- | --- |
| Web application | React and FastAPI, up to 60 seconds per recording on the hosted demo |
| Inference | Private M9 Guarded archive with two FP32 ONNX graphs, CPU only |
| Reporting | Built-in summary, optional Gemini wording with consent, PDF and CSV downloads |
| Event-level research | Separate offline experiments. No event detector or private weights are distributed with this release. |

### Why M9 Guarded

We compared all four candidates on the same [Project Boli](https://github.com/projectboli/Project_Boli_Dataset/tree/797ce2f3132b8cb9cc17ff12b3d0e9d977a2f432) recordings. Of 540 overlapping windows, two failed the shared audio check. The remaining 538 included 167 with a labeled sound repetition, prolongation or block and 371 without one.

| Detector | Correct highlights | False highlights | Uncertain | Balanced accuracy for highlighting |
| --- | ---: | ---: | ---: | ---: |
| v1.0 INT8 | 79 | 135 | 0 | 55.46% |
| B+ speaker-balanced | 105 | 137 | 0 | 62.97% |
| M6 Combined | 82 | 103 | 325 | 60.67% |
| **M9 Guarded** | **89** | **75** | **357** | **66.54%** |

The comparison measures whether a window is highlighted. Uncertain windows count as unhighlighted and remain in the denominator. Balanced accuracy averages the proportion of labeled windows highlighted and the proportion of negative windows left unhighlighted. B+ found the most positives. M9 gave the best balance on this sample and cut false highlights by 60 versus v1.0.

**Important limitation.** M9 was uncertain on 76 positive and 281 negative windows. Two more positives received “No clear signs.” On the 276 usable non-overlapping Personal clips, M9 produced 46 correct and 34 false highlights, compared with 44 and 68 for v1.0. These are repeated observations from 23 recordings by 15 speakers. They do not establish reliability for children, a clinical population or a new language. See [evaluation details](RESEARCH.md).

## Getting started

The default branch, `main`, contains the web app and the ChildFluency-Net research pipeline. The private model archive is excluded from Git.

- **Try the app** with a permitted adult sample in the [hosted demo](https://vaani-web-3050.onrender.com/).
- **Build the interface and run the frontend tests** without model access using the [local setup](#local-setup).
- **Run inference** with an authorized M9 archive using the [Python instructions](#run-the-complete-app-with-a-private-archive). The [INT8 instructions](INT8.md) cover v1.0 rollback only.
- **Explore the research** in the [training and evaluation code](src/models/). Training is separate from serving the app.

## Use the demo

1. Choose **Upload file** or **Record audio**. Use 4–60 seconds of audio, up to 16 MiB. The file picker accepts WAV, MP3, FLAC, M4A, OGG, WebM, AAC and MP4. Decoding depends on the browser. Microphone recording requires browser permission.
2. Preview the audio, confirm permission and select **Analyze speech**. Keep the tab open while the app processes the recording. Longer recordings require several requests. The progress display shows when the app is waiting for the server.
3. In **Personal**, select a numbered bar or a clip to replay it. Amber means **Possible stuttering**, purple means **Uncertain**, and green means **No clear signs**. Gray clips need an audio check or are too short to score. When some clips are highlighted, **Highlights only** narrows the list without changing the timeline, clip numbers, summary or PDF.
4. In **Research**, select a bar to hear its four-second window, inspect the score, export a CSV or print the results. Changing views reuses the existing analysis. Where two highlighted windows overlap, replay the shared two seconds. This is a navigation aid. The event may lie outside the overlap.
5. Add listener notes for a repetition, prolongation, block or uncertainty. Notes stay in the results view and CSV. The optional experimental sound repetition cue appears only in Research and its CSV when enabled. Automatic block and prolongation labels are withheld because false alerts were frequent.

**How to interpret a result.** A 10-second recording gives Personal two full clips (0–4 and 4–8 seconds) and a playable, unscored ending (8–10 seconds). Research also checks 2–6 and 6–10 seconds. A result of `22/22` means all 22 scored windows were highlighted. A single event may contribute to several windows. M9 uses fixed decision bands, so the old threshold slider is hidden.

**Privacy.** The browser decodes the recording locally and sends audio samples to the server for inference. The request omits the original filename and container metadata. The application keeps no recording history. The hosting provider processes requests and may retain operational logs. PDF and CSV files are generated in the browser.

### Personalized speech summaries

The Personal report and PDF use the same summary. Vaani calculates which clips were highlighted, how many were scored and where to start replay. Adjacent marked clips form one playable section. A quiet or unmarked clip separates two sections. The summary describes the recording in order and reports how many analyzed four-second clips showed possible signs of stuttering. The clip count cannot tell you how many times a person stuttered. Uncertain clips count as checked and appear separately in the report. Unusable and incomplete clips stay outside the count. When uncertainty is present and no Personal clip is highlighted, Vaani keeps its built-in explanation and skips the provider call.

In the adult research demo, select **Generate a Gemini report for this recording** before analysis to request a fresh report. It is off by default and resets when the recording changes. With consent, the server sends Gemini 3.1 Flash-Lite the actual duration, threshold, clip counts, clip timings, scores, flags, all marked time ranges and separate overlapping research windows. Quiet and incomplete clips have null scores. The request excludes the audio, original filename, reference, listener notes, pattern cues and user identifiers. There is no startup request or shared report cache.

Use only non-sensitive adult test samples for professional, non-clinical research in [supported regions](https://aistudio.google.com/docs/available-regions) outside the EEA, UK and Switzerland. Google may use free-tier inputs and outputs for product improvement and human review. Exclude patient data, confidential information and personal information. Read [Google’s Gemini API terms](https://aistudio.google.com/docs/terms).

The **Summary** section shows a built-in report immediately. When a Gemini response passes checks for statements, clip counts and all time ranges, the Personal view and subsequent PDF downloads use it. These checks cannot guarantee accurate interpretations. Review the original clips. Missing consent or key, quota limits, expired results, errors and invalid responses leave the built-in guide in place.

## Architecture

```mermaid
flowchart TB
    subgraph Browser
        A["File or microphone"] --> B["Decode to 16 kHz mono PCM"]
        B --> C["Schedule overlapping requests"]
        D["Restore recording timestamps"] --> E["Personal timeline and PDF"]
        D --> F["Research scores and CSV"]
    end
    subgraph Server
        G["FastAPI validation and limits"] --> H["Complete audible windows"]
        H --> I["ONNX Runtime on CPU"]
        J["Verify private M9 archive"] --> I
    end
    I -->|Opt-in numeric results| L["One-time recording reference"]
    L -->|POST /report| M["Gemini summary from ordered scores"]
    M -->|Checked report| E
    C -->|POST /predict| G
    I -->|JSON scores| D
    K["Local file or pinned private model"] --> J
```

- **Browser.** The live profile allows eight seconds per request. A 60-second recording produces nine eight-second requests and one six-second request. Adjacent requests share two seconds of context. Each complete window is scheduled once.
- **Server.** Four-second windows advance by two seconds. Windows with root mean square amplitude below `0.001` are skipped. A full minute yields at most 29 scores. Audio without complete, audible coverage remains gray.
- **Model.** The CPU runtime combines the M6 student and an acoustic encoder with a sound repetition guard. Both graphs process four-second audio features. There is no transcription. The server also rejects constant signals and near-pure tones. The signal check does not establish that a recording contains speech.

## Technology and source layout

| Layer | Implementation |
| --- | --- |
| Web client | React 19, TypeScript 5.9, Vite 7, Web Audio API, MediaRecorder, pdf-lib |
| HTTP API | Python 3.11, FastAPI, Pydantic, Uvicorn |
| Inference | NumPy, ONNX Runtime 1.26.0 with the CPU provider, PyYAML |
| Delivery | Node.js 24 build stage, Docker, Render web service, optional private Hugging Face Hub download |

The web application uses the following entry points.

| Path | Responsibility |
| --- | --- |
| `frontend/app.tsx`, `frontend/chunks.ts` | Capture, audio conversion, consent, request scheduling, cancellation and retries |
| `frontend/overview.ts`, `frontend/Results.tsx`, `frontend/report.ts` | Four-second clips, playback, research details and exports |
| `frontend/package.json`, `frontend/package-lock.json` | Build script and locked frontend dependencies |
| `src/api/app.py` | Startup, model verification, HTTP routes, window selection and static serving |
| `src/api/report_wording.py` | Assemble recording scores, request a Gemini report and check the response |
| `src/api/guarded.py`, `src/api/int8.py` | M9 feature extraction, guard and inference, plus the legacy INT8 runtime |
| `params.yaml`, `requirements_int8.txt` | Audio parameters and pinned Python runtime dependencies |
| `tests/`, `scripts/check_vaani_demo.py` | Client tests and a local generated-tone smoke test |
| `Dockerfile.int8`, `.dockerignore`, `render.yaml` | Image build stages, allowed build inputs and Render service settings |

### Research pipeline

ChildFluency-Net explores whether combining acoustic and linguistic information helps detect stuttering-like disfluencies. The research code pairs a WavLM acoustic encoder with a linguistic position encoder. The latter uses six features, including sentence position, word class and proximity to a clause boundary. The training code separates pretraining on SEP-28k speech from a second stage using UCLASS data.

| Path | Responsibility |
| --- | --- |
| `data/`, `dvc.yaml`, `params.yaml` | Manifests, DVC data pointers, pipeline stages and parameters |
| `src/data/` | Manifest creation, segmentation, augmentation and dataset loading |
| `src/features/` | Linguistic feature extraction using WhisperX and spaCy |
| `src/models/` | PyTorch encoders, model fusion, training and evaluation |

The research tree alone does not supply the data, complete training environment or weights needed to reproduce the hosted model.

## Local setup

These commands use Windows PowerShell, Git, Node.js 24 with npm, and 64-bit Python 3.11. Start in a directory where `vaani-web` and `vaani-env` do not already exist. The separate checkout leaves any research workspace untouched.

### Build and test without a model

```powershell
git clone --depth 1 --branch v1.1 https://github.com/ThE-GuY-sHuBhAm/ChildFluency-Net.git vaani-web
Set-Location vaani-web
node --version
npm.cmd --prefix frontend ci --no-audit --no-fund
npm.cmd --prefix frontend run build
node --test tests/chunks.test.mjs tests/overview.test.mjs
```

The build type-checks the client and writes `frontend/dist/`. Run `python -m unittest discover -s tests -p test_report_wording.py` for the offline provider tests. The tests cover chunk boundaries, silence, retries, cancellation, consecutive clips and PDF generation. They use simulated HTTP responses. The build alone does not start an inference service. Keep generated `frontend/dist/` and `frontend/node_modules/` directories out of commits.

### Run the complete app with a private archive

Obtain the authorized `vaani-guarded-v11.zip` and its trusted SHA-256 from the model maintainer. Keep the ZIP intact outside the repository. The two internal paths are `baseline/student.onnx` and `model.onnx`. No model is downloaded during the frontend build.

From the web checkout, confirm that `python` resolves to Python 3.11 before creating the environment.

```powershell
python --version
python -m venv ..\vaani-env
..\vaani-env\Scripts\python.exe -m pip install --disable-pip-version-check -q -r requirements_int8.txt
..\vaani-env\Scripts\python.exe -m pip check
..\vaani-env\Scripts\python.exe -m unittest discover -s tests -p test_guarded.py
```

Set `DISFLUENCY_CHECKPOINT` to the absolute path of the private ZIP in this PowerShell session. Replace the example path and compare the displayed hash with the trusted digest before continuing.

```powershell
$env:DISFLUENCY_CHECKPOINT = "C:\private\vaani-guarded-v11.zip"
Get-FileHash -LiteralPath $env:DISFLUENCY_CHECKPOINT -Algorithm SHA256
```

After verifying the hash, start the server in the same terminal.

```powershell
$env:VAANI_PUBLIC_DEMO = "1"
$env:VAANI_GUARDED = "1"
$env:VAANI_DEMO_SECONDS = "8"
$env:VAANI_GUARDED_SHA256 = (Get-FileHash -LiteralPath $env:DISFLUENCY_CHECKPOINT -Algorithm SHA256).Hash
..\vaani-env\Scripts\python.exe -m uvicorn src.api.app:app --host 127.0.0.1 --port 8010 --workers 1
```

Open [the local app](http://127.0.0.1:8010/). FastAPI serves the compiled frontend and API together. In a second PowerShell terminal at the web checkout, check readiness and run the smoke test.

```powershell
Invoke-RestMethod http://127.0.0.1:8010/ready
Invoke-RestMethod http://127.0.0.1:8010/model/info
..\vaani-env\Scripts\python.exe scripts\check_vaani_demo.py
```

The smoke test expects the public demo on port 8010. With the eight-second setting it checks generated four- and eight-second tones, the number of windows and the score range. It does not evaluate speech accuracy. Press Ctrl+C in the server terminal to stop it.

## Configuration

The table covers the M9 runtime. Set values in the process environment or the hosting service's settings. Keep credentials out of source control, build arguments and browser code.

| Name | When needed | Meaning |
| --- | --- | --- |
| `VAANI_PUBLIC_DEMO` | Required, set by the image | `1` enables the consent-protected PCM route and demo limits. |
| `VAANI_GUARDED` | Required, set by the image | `1` selects the M9 loader and takes priority over legacy VAANI_INT8. The demo image omits the PyTorch research stack. |
| `GEMINI_API_KEY` | Optional | Server-only key for per-recording Gemini reports in the M9 demo. Keep it out of the frontend and Git. |
| `VAANI_GUARDED_SHA256` | Required | Expected SHA-256 of the trusted ZIP. The server checks it at startup. |
| `VAANI_DEMO_SECONDS` | Set to `8` to match the live profile | Maximum seconds per request. Accepted range is 4–30, with an application default of 30. |
| `DISFLUENCY_CHECKPOINT` | Local path override | Path to the archive. The default is `models/vaani-guarded-v11.zip` under the application root. An existing local file takes priority. |
| `VAANI_MODEL_REPO` | Required for remote retrieval | Private Hugging Face model repository ID in `owner/repository` form. |
| `VAANI_GUARDED_REVISION` | Required for remote retrieval | Full 40-character hexadecimal commit ID containing the ZIP. |
| `VAANI_MODEL_TOKEN` | Required for remote retrieval | Secret read token scoped to the private model repository. |
| `PORT` | Container startup | Uvicorn's listening port. The image defaults to 8000. The local command explicitly uses 8010. |

## HTTP API

The web demo serves the UI and API on the same origin. Interactive OpenAPI documentation is disabled in public mode.

| Method | Path | Response |
| --- | --- | --- |
| GET | `/` | Compiled web interface when the frontend build exists |
| GET | `/health` | Process status, model-loaded flag and device |
| GET | `/ready` | Health response when loaded, otherwise HTTP 503 |
| POST | `/report` | Opt-in Gemini report for a completed recording. Returns `summary` as text or null on provider failure. |
| GET | `/model/info` | Application version (`app_version`), model metadata, sample rate, window and stride, request and recording limits |
| POST | `/predict` | Scores for one PCM request. Omit the threshold. M9 accepts only its fixed high cutoff of 0.775. |

### Report contract

For eligible opt-in requests only, send `X-Vaani-Report: adult-nonsensitive-research` and `X-Vaani-Consent: adult-sample` on each prediction and the final report request. Forward the returned `X-Vaani-Reference` header on the next prediction, including after a silent chunk. The single worker keeps only the threshold, numerical scores and decisions in memory behind a rotating random reference. It expires after 15 minutes of inactivity or when consumed.

Once all chunks are complete, POST JSON with `reference` (the last reference) and `duration_seconds` (the decoded recording length) to `/report`. The server accepts no client prompt or score array. It consumes the reference once, checks the window count and sends at most one provider request. The shared limit is three report requests per minute. Missing consent or configuration returns 403, incomplete or expired analyses return 422 and throttling returns 429.

### Prediction contract

- Send raw mono **16 kHz signed 16-bit little-endian PCM** without a WAV header or multipart wrapper. At the live setting, each request contains 128,000–256,000 bytes (4–8 seconds).
- Set `Content-Type: application/octet-stream` and `X-Vaani-Consent: adult-sample`. Send a fixed `Content-Length` with no transfer encoding. If an `Origin` header is present, it must match the host with HTTP or HTTPS.
- The response includes `filename` (always `sample`), `duration_sec`, `threshold`, `n_windows_total`, `n_windows_positive`, `positive_rate`, `mean_window_score`, `window_scores`, `processing_time_sec` and `note`.
- Each window contains `window_idx`, `start_sec`, `end_sec`, `sld_prob`, `prediction` and `repetition_cue`. Times are relative to the request. The browser restores the original offsets.
- Use `prediction` for the decision. Scores at or below 0.255 receive `below_threshold`. Scores at or above 0.775 receive `SLD`. An intermediate score of at least 0.55 can also receive `SLD` when supported by a sound repetition cue. All other intermediate scores receive `uncertain`. The experimental cue cannot confirm a type or an event count.

| HTTP status | What to check |
| --- | --- |
| 403, 411, 415 | Consent or origin, fixed body length, and media type respectively |
| 408, 413 | Upload timeout or request over the configured byte limit |
| 422 | Invalid threshold, short or odd-length PCM, or no usable windows. `X-Vaani-Silence: 1` identifies the last case. |
| 429 | The worker is busy or its shared quota is exhausted. Respect `Retry-After`. |
| 503 | Model unavailable |

## Deploying on Render

Use [Dockerfile.int8](Dockerfile.int8) and the [service configuration](render.yaml) for a new deployment. The existing service is named `vaani-web`. The example Blueprint names its service `vaani-guarded`. The Dockerfile and requirements filenames are retained for compatibility. The hosted model runs in FP32.

1. Confirm permission to serve the model. For remote retrieval, store `vaani-guarded-v11.zip` at the root of a private Hugging Face model repository. Record the trusted archive digest and immutable model revision.
2. Connect `main` as a Docker web service with build context `.`, Dockerfile `./Dockerfile.int8` and health check `/ready`. The Blueprint specifies one free instance with automatic deployments disabled.
3. Set the three remote retrieval variables and `VAANI_GUARDED_SHA256` in Render. Confirm both mode flags are `1` and `VAANI_DEMO_SECONDS` is `8`. The image builds the client first, then runs a single non-root Uvicorn worker.
4. To enable optional Gemini reports, add `GEMINI_API_KEY` to the service environment before deploying. Confirm `gemini_reports` is true in `/model/info`. The server never exposes the key.
5. After deployment, check `/ready` and `/model/info` on your service URL. Expect `app_version` to be `1.1.0`, `detector` to be `M9 Guarded`, `precision` to be `fp32`, `max_seconds` to be `8` and `max_recording_seconds` to be `60` for this profile. The hosted demo exposes [readiness](https://vaani-web-3050.onrender.com/ready) and [model metadata](https://vaani-web-3050.onrender.com/model/info) for comparison.

## Operational limits

- One analysis request runs at a time. The worker admits six attempts per rolling minute across visitors. A full recording can take several minutes. The browser retries a busy request up to 12 times.
- Quiet, constant and near-pure-tone windows and incomplete tails may go unscored. Green means the model found no clear signs in that clip. A green result can still miss stuttering.
- The consent header communicates permission for each request. It cannot verify age or identity. The demo provides no user accounts or longitudinal tracking.
