# Vaani Web release notes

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
