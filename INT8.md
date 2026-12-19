# Vaani experimental CPU demo

## The two archives

- `.local/quantization/vaani-int8.zip` is a **private model**. Keep the ZIP intact. The model loader reads individual ONNX graphs directly from it. Never commit this file or put it in a web directory.
- `.local/vaani-render-int8.zip` contains the **demo source** and the free Render Blueprint. It excludes model files, recordings, research data, credentials and evaluation outputs. Extract this archive before building.

The original epoch 24 PyTorch checkpoint, the Windows GPU app and the full-precision Render configuration remain independent. The quantized copy only accepts four-second, 16 kHz mono windows. A request can contain overlapping windows. Each window is scored separately to keep dynamic quantization independent of other clips.

## Running locally

Use Docker Desktop from the project root. The demo is bound to loopback only. Adjust the path to the private archive if testing from a separate source checkout.

```powershell
$weights = (Resolve-Path .\.local\quantization\vaani-int8.zip).Path
$digest = (Get-FileHash $weights -Algorithm SHA256).Hash
docker build -f Dockerfile.int8 -t vaani:int8 .
docker run --rm -d --name vaani-preview --cpus 0.1 --memory 512000000 --memory-swap 512000000 -e VAANI_INT8_SHA256=$digest -e VAANI_DEMO_SECONDS=8 --mount "type=bind,source=$weights,target=/app/models/vaani-int8.zip,readonly" -p 127.0.0.1:8010:8000 vaani:int8
docker logs vaani-preview
```

When startup completes, visit the [local preview](http://127.0.0.1:8010/). Run `python scripts/check_vaani_demo.py` for generated tone checks. Stop the container with `docker stop vaani-preview`. The normal app is still available through `start-local.cmd` on port 8000.

## Optional hosting

This is a research prototype for occasional, permitted adult samples. The browser accepts 4–60 seconds and up to 16 MiB. Keep the page open during analysis. A full minute can take several minutes. The interface sends audio to the host after confirmation. It sends no original filename and keeps no recording history. Providers may retain operational logs. Never upload children's recordings or sensitive details to a public demo.

On the free profile, `/model/info` advertises `max_recording_seconds=60` for the browser and `max_seconds=8` for each PCM request. A minute contains 29 complete four-second windows. The browser sends nine eight-second chunks starting six seconds apart and a final six-second chunk at 54 seconds. The two-second overlap keeps each window intact and scores it once. Silent windows are skipped. The browser combines scores by their original timestamps and waits when the server returns a retry delay.

1. Before publishing, review permission to use the trained model, hosting terms and costs. Read [Render compute plans](https://render.com/docs/compute-plans) and [free web service limits](https://render.com/docs/free). Free services can sleep after inactivity. Restarting can require downloading the model again. Frequent downloads can trigger external traffic restrictions.
2. If approved for deployment, put only `vaani-int8.zip` at the root of a **private** Hugging Face model repository. Record its commit ID and archive SHA-256. Use a read-only token restricted to that repository. A Hugging Face Space is unnecessary.
3. Connect a private source repository containing the extracted source bundle to Render. That bundle renames `render.int8.yaml` to `render.yaml`. When using the original project directly, explicitly select `render.int8.yaml`. The project's default `render.yaml` selects paid compute.
4. Check the service shows the **free** plan before applying anything. Supply the following values in Render's settings. Keep credentials out of files and build arguments.

| Setting | Value |
| --- | --- |
| `VAANI_MODEL_REPO` | Private model ID, e.g. `owner/vaani-int8` |
| `VAANI_MODEL_REVISION` | Full 40-character commit ID |
| `VAANI_MODEL_TOKEN` | Fine-grained token with model read access only |
| `VAANI_INT8_SHA256` | SHA-256 of the trusted private ZIP |

5. Check `/ready` and `/model/info` over HTTPS, confirm `precision` is `int8`, and test a short permitted sample. Monitor memory, latency and usage after cold starts. The app admits one analysis at a time and six attempts per minute across the service. Stop sharing if it cannot keep up. Suspend the service and revoke the token to withdraw access.

## Reading results

Personal is the default view. Amber covers the union of highlighted windows, including any surrounding audio within those windows. Touching and overlapping highlights appear as one playable section. Green covers other analyzed audio. Gray marks intervals without a scored window, including incomplete tails. These sections are listening cues, and the count does not measure speech events or severity.

Download PDF creates a personal listening guide in the browser without the audio, source filename or technical scores. Research shows individual window scores and retains the CSV and print options. Switching views uses the existing result. No additional audio is sent. Run the frontend tests from the repository root with Node 24 after installing the frontend dependencies.

```powershell
node --test tests/chunks.test.mjs tests/overview.test.mjs
```

## Reproduction in the full research workspace

The original source is `models/stage2_fyp_best.pt`. The exporter checks its SHA-256, loads it read-only, converts the six large projections in each of 24 transformer blocks to per-channel dynamic INT8, and leaves the convolutional, positional, normalization, linguistic and scoring components in FP32. Both original output heads are retained. No training or calibration data is used for export.

In a fresh workspace with the original training environment, use Python 3.11, Torch 2.6, Transformers 4.57.6, ONNX Runtime 1.26.0, ONNX 1.20.1 and ml_dtypes 0.5.4. The local exporter also looks under `.local/onnx-export-deps`. Existing archives and result files are protected against replacement. Run the commands once in a new workspace when reproducing them.

```powershell
.\venv\Scripts\python.exe scripts\quantize_vaani.py
.\venv\Scripts\python.exe scripts\validate_vaani.py original
.\venv\Scripts\python.exe scripts\validate_vaani.py int8
.\venv\Scripts\python.exe scripts\package_render.py --int8
```

Validation uses the original speaker split with seed 42 and threshold 0.50. The app uses six fixed linguistic inputs of 0.5. The research comparison uses the stored features. High F1 on this imbalanced split cannot establish clinical accuracy. Evaluate false positives and missed events separately.
