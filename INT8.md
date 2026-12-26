# Vaani Web v1.0 · Private INT8 deployment

> **Archived instructions.** Run these commands only in a checkout of the [v1.0 tag](https://github.com/ThE-GuY-sHuBhAm/ChildFluency-Net/tree/v1.0). The current [v1.1 setup](README.md#local-setup) uses M9 Guarded and different archive pins.

The release tag is `v1.0`. Check that `GET /model/info` returns `app_version` equal to `1.0.0`, `precision` equal to `int8` and `epoch` equal to `24`. The application version and training epoch are separate identifiers. Keep the same verified archive when updating the web interface. The offline event detectors use a different input and output pipeline.

## Private inference archive

The Docker build uses the public source files in this checkout. Runtime inference requires a separate, authorized `vaani-int8.zip` archive. Keep the ZIP intact and verify it against the trusted SHA-256. Never commit it, copy it into the image or place it under the frontend directory.

The quantized model accepts four-second, 16 kHz mono windows. A request can contain overlapping windows. Each window is scored separately to keep dynamic quantization independent of other clips.

## Running locally

Use Docker Desktop from the project root. The demo is bound to loopback only. Replace the example path with the absolute path of your verified archive outside the repository.

```powershell
$weights = (Resolve-Path "C:\private\vaani-int8.zip").Path
$digest = (Get-FileHash $weights -Algorithm SHA256).Hash
docker build -f Dockerfile.int8 -t vaani:int8 .
docker run --rm -d --name vaani-preview --cpus 0.1 --memory 512000000 --memory-swap 512000000 -e VAANI_INT8_SHA256=$digest -e VAANI_DEMO_SECONDS=8 --mount "type=bind,source=$weights,target=/app/models/vaani-int8.zip,readonly" -p 127.0.0.1:8010:8000 vaani:int8
docker logs vaani-preview
```

When startup completes, visit the [local preview](http://127.0.0.1:8010/). Run `python scripts/check_vaani_demo.py` for generated tone checks. Stop the container with `docker stop vaani-preview`.

## Optional hosting

This is a research prototype for occasional, permitted adult samples. The browser accepts 4–60 seconds and up to 16 MiB. Keep the page open during analysis. A full minute can take several minutes. The interface sends audio to the host after confirmation. It sends no original filename and keeps no recording history. Providers may retain operational logs. Never upload children's recordings or sensitive details to a public demo.

On the free profile, `/model/info` advertises `max_recording_seconds=60` for the browser and `max_seconds=8` for each PCM request. A minute contains 29 complete four-second windows. The browser sends nine eight-second chunks starting six seconds apart and a final six-second chunk at 54 seconds. The two-second overlap keeps each window intact and scores it once. Silent windows are skipped. The browser combines scores by their original timestamps and waits when the server returns a retry delay.

1. Before publishing, review permission to use the trained model, hosting terms and costs. Read [Render compute plans](https://render.com/docs/compute-plans) and [free web service limits](https://render.com/docs/free). Free services can sleep after inactivity. Restarting can require downloading the model again. Frequent downloads can trigger external traffic restrictions.
2. If approved for deployment, put only `vaani-int8.zip` at the root of a **private** Hugging Face model repository. Record its commit ID and archive SHA-256. Use a read-only token restricted to that repository. A Hugging Face Space is unnecessary.
3. For a new deployment, connect `main` to Render. Use [render.yaml](render.yaml) with [Dockerfile.int8](Dockerfile.int8) at the repository root. Check the target service before applying the Blueprint to avoid creating an extra service.
4. Check the service shows the **free** plan before applying anything. Supply the following values in Render's settings. Keep credentials out of files and build arguments.

| Setting | Value |
| --- | --- |
| `VAANI_MODEL_REPO` | Private model ID, e.g. `owner/vaani-int8` |
| `VAANI_MODEL_REVISION` | Full 40-character commit ID |
| `VAANI_MODEL_TOKEN` | Fine-grained token with model read access only |
| `VAANI_INT8_SHA256` | SHA-256 of the trusted private ZIP |

5. Check `/ready` and `/model/info` over HTTPS, confirm `precision` is `int8`, and test a short permitted sample. Monitor memory, latency and usage after cold starts. The app admits one analysis at a time and six attempts per minute across the service. Stop sharing if it cannot keep up. Suspend the service and revoke the token to withdraw access.

## Reading results

Personal divides the recording into consecutive four-second clips. Each full clip uses the score from its exact start and end time. Amber marks clips to replay, green marks scores below the threshold and gray marks quiet clips or an incomplete ending. All clips remain playable. The summary counts only scored clips. Research also includes windows that start halfway through a clip.

Download PDF creates a personal listening guide in the browser without the audio, source filename or technical scores. Research shows individual window scores and retains the CSV and print options. Switching views uses the existing result. No additional audio is sent. Run the frontend tests from the repository root with Node 24 after installing the frontend dependencies.

```powershell
node --test tests/chunks.test.mjs tests/overview.test.mjs
```

## Model provenance

The demo uses a quantized copy of the epoch 24 checkpoint with fixed linguistic inputs. The private source checkpoint, export tooling and evaluation datasets are outside this public release. The [README](README.md) describes the required archive layout, request format, deployment settings and interpretation limits.
