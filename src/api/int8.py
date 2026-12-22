"""Bounded-memory inference for the separate Vaani ONNX archive."""
import zipfile

import numpy as np
import onnxruntime as ort


class Int8Model:
    """Load one network section at a time. Process each window independently."""
    def __init__(self, path, threads=1):
        self.path = path
        self.options = ort.SessionOptions()
        self.options.intra_op_num_threads = threads
        self.options.inter_op_num_threads = 1
        self.options.enable_cpu_mem_arena = False
        self.options.enable_mem_pattern = False
        self.options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
        self.blocks = [f"block{i:02d}" for i in range(24)]
        with zipfile.ZipFile(path) as archive:
            expected = ["features", "position", *self.blocks, "heads"]
            if archive.namelist() != [n + ".onnx" for n in expected]:
                raise ValueError("Invalid Vaani archive layout")

    def _session(self, archive, name):
        data = archive.read(name + ".onnx")
        return ort.InferenceSession(data, sess_options=self.options, providers=["CPUExecutionProvider"])

    def evaluate(self, audio, features=None):
        if audio.ndim != 2 or audio.shape[1] != 64000:
            raise ValueError("Expected four-second windows at 16 kHz")
        with zipfile.ZipFile(self.path) as archive:
            part = self._session(archive, "features")
            states = [part.run(None, {"audio": window[None]})[0] for window in audio]
            del part
            part = self._session(archive, "position")
            for i, state in enumerate(states):
                states[i], bias = part.run(None, {"hidden": state})
            del part
            for name in self.blocks:
                part = self._session(archive, name)
                for i, state in enumerate(states):
                    states[i] = part.run(None, {"hidden": state, "bias": bias})[0]
                del part
            part = self._session(archive, "heads")
            def predict(lpe):
                logits = np.array([part.run(["sld"], {"hidden": h, "lpe": x[None]})[0].item()
                                   for h, x in zip(states, lpe)])
                return 1 / (1 + np.exp(-logits))
            neutral = predict(np.full((len(audio), 6), 0.5, dtype=np.float32))
            return neutral, None if features is None else predict(features)
