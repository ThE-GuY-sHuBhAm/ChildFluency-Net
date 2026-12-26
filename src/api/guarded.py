"""CPU inference for the two private ONNX graphs used in Vaani Web v1.1."""
import zipfile

import numpy as np
import onnxruntime as ort

edges = 700 * (np.geomspace(1 + 80/700, 1 + 7600/700, 66) - 1)
hz = np.fft.rfftfreq(512, 1/16000)[:, None]
slope = (hz-edges[:-1]) / np.diff(edges)
bank = np.maximum(0, np.minimum(slope[:, :-1], -slope[:, 1:])).astype('f')
bank /= bank.sum(0)
window = np.hanning(512).astype('f')

def frontend(audio):
    a = np.asarray(audio,dtype='f')
    if a.ndim != 2 or a.shape[1] != 64000 or not np.isfinite(a).all():
        raise ValueError("Expected four-second mono windows")
    # Pre-emphasis, then 32 ms Hann windows with a 20 ms hop.
    x = a.copy()
    x[:,1:] -= .97*a[:,:-1]
    x[:,0] = 0
    frames = np.lib.stride_tricks.sliding_window_view(x,512,axis=1)[:,::320,:]
    spectrum = np.fft.rfft(frames*window,axis=2)
    power = (spectrum.real**2+spectrum.imag**2).astype('f')
    mel = power @ bank
    # Per-window peak normalization preserves dynamics within a window.
    logmel = np.log(np.maximum(mel,1e-10))
    return np.maximum(-16,logmel-logmel.max(axis=(1,2),keepdims=True)).transpose(0,2,1).copy()


mel = np.linspace(0, 15 + np.log(8) * 27 / np.log(6.4), 82)
freq = np.where(mel < 15, mel * 200 / 3, 1000 * np.exp((mel - 15) * np.log(6.4) / 27))
hz = np.arange(201)[:, None] * 40
slope = (hz - freq[:-1]) / np.diff(freq)
filters = (np.maximum(0, np.minimum(slope[:, :-1], -slope[:, 1:])) * 2 / (freq[2:] - freq[:-2])).astype('f')
taper = np.hanning(401)[:-1].astype('f')

def features(a):
    a = np.asarray(a, dtype='f')
    if a.ndim != 2 or a.shape[1] != 64000 or not np.isfinite(a).all():
        raise ValueError('Expected finite 16 kHz four-second mono windows')
    frames = np.lib.stride_tricks.sliding_window_view(
        np.pad(a, ((0,0),(200,200)),mode='reflect'), 400, axis=1)[:, :-1:160]
    spec = np.fft.rfft(frames*taper,axis=-1)
    power = (spec.real**2+spec.imag**2).astype('f')
    m = np.log10(np.maximum(power@filters,1e-10))
    m = np.maximum(m,m.max((1,2),keepdims=True)-8.)
    return np.ascontiguousarray((m.transpose(0,2,1)+4)/4,dtype='f')


def valid_signal(samples):
    """Decline constant and single-tone input. This is not a speech detector."""
    if len(samples)!=64000 or not np.isfinite(samples).all():
        return False
    centered=samples-samples.mean()
    if np.mean(centered*centered)<1e-6:
        return False
    # 0.25 Hz bins for a four-second window. A Hann taper limits leakage.
    power=np.abs(np.fft.rfft(centered*np.hanning(len(samples))))**2
    peak=int(power.argmax())
    # Require an almost ideal tone (-50 dB residual). Recorded speech with
    # strong mains hum can have over 98% of the energy at a single frequency.
    total=power.sum()
    return bool(total>0 and power[max(0,peak-8):peak+9].sum()<.99999*total)


LOW, HIGH = .255, .775


def decisions(scores, events):
    """M8 bands with the frozen M9 sound-repetition guard."""
    if (events.shape != (len(scores), 3) or not np.isfinite(events).all()
            or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1))):
        raise ValueError("Invalid detector output")
    repetition = events[:, 0] >= 1.25
    review = (scores >= HIGH) | ((scores >= .55) & repetition)
    labels = np.where(review, "SLD", np.where(scores <= LOW, "below_threshold", "uncertain"))
    return labels, review & repetition


class GuardedModel:
    def __init__(self, path):
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        options.enable_cpu_mem_arena = options.enable_mem_pattern = False
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        with zipfile.ZipFile(path) as archive:
            def load(name):
                return ort.InferenceSession(archive.read(name), options, providers=["CPUExecutionProvider"])
            self.student = load("baseline/student.onnx")
            self.encoder = load("model.onnx")

    def predict(self, audio):
        p = self.student.run(["probability"], {"logmel": frontend(audio)})[0]
        p = np.clip(p.astype(float), 1e-6, 1 - 1e-6)
        previous, auxiliary, events = self.encoder.run(None, {"features": features(audio)})
        logits = (.55 * np.log(p / (1 - p)) + previous) * .9 + auxiliary * .1
        scores = 1 / (1 + np.exp(-np.clip(logits, -40, 40)))
        return scores, *decisions(scores, events)
