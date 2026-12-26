# Vaani Web release notes

## v1.1

- Switched the hosted demo to the private M9 Guarded CPU model. The old Dockerfile name remains compatible with the existing Render service. The v1.0 tag and archive are retained separately.
- Replaced the web threshold slider with fixed decision bands. API clients should omit the threshold parameter and read each window's prediction. See the [comparison and trade-offs](RESEARCH.md).
- Added uncertain and unusable audio states, including a playable timeline when no clip can be scored. Both built-in and opt-in reports use server decisions. The PDF includes uncertainty.
- Added two-second overlap playback, listener notes and optional experimental sound repetition cues in Research. Automatic block and prolongation labels and exact counts remain unavailable.

## v1.0

The first tagged research demo uses the same private INT8 model and default threshold as the preceding deployment.

### Listening and playback

- Review an adult sample of 4–60 seconds. The Personal view groups adjacent highlights into replayable sections. Research includes overlapping windows.
- Use **Highlights only** to narrow the clip list while keeping the original numbering and times. **Back to recording** returns to the audio controls without clearing the result.
- Read the built-in summary immediately. Optional Gemini wording requires separate consent. Export the Personal guide as a PDF or Research scores as CSV.

### Transparency and privacy

- The upload screen explains the adult-sample restriction before selection. The Research dialog gives the model’s validation counts, including false positives.
- The interface, PDF creator metadata and model information endpoint identify the application version.
- Weights, recordings, reviewer records and private experiment outputs remain outside the release. See [research findings](RESEARCH.md) for the limits of the model.

### Verification

The release checks cover TypeScript compilation, chunk scheduling, report fallback, PDF generation, desktop and mobile layouts, consent, playback, filtering and exports. A local model smoke test uses generated four- and eight-second signals. It checks the inference path, without measuring speech accuracy.
