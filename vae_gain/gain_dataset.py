"""
Load the dataset written by make_gain_dataset.py.

    from gain_dataset import GainDataset
    ds = GainDataset("../Data/gain_dataset")
    x_tr = ds.input("train")                 # DI, train time range
    y_tr = ds.target(0.5, "train")           # amp output at gain 0.5
    for g in ds.train_gains: ...             # never includes ds.holdout_gains
    x_sw, gain_curve, y_sw = ds.sweep()      # knob turned 0 -> 1 on the test part
"""
import json
import os

import numpy as np
import soundfile as sf


class GainDataset:
    def __init__(self, root):
        self.root = root
        with open(os.path.join(root, "metadata.json")) as f:
            self.meta = json.load(f)
        self.sr = self.meta["sr"]
        self.gains = self.meta["gains"]
        self.train_gains = self.meta["train_gains"]
        self.holdout_gains = self.meta["holdout_gains"]
        self._x = self._read(self.meta["input"])
        self._y = {}

    def _read(self, name):
        y, sr = sf.read(os.path.join(self.root, name), dtype="float32")
        assert sr == self.sr, f"{name}: expected {self.sr} Hz, got {sr}"
        return y

    def _slice(self, split):
        if split is None:
            return slice(None)
        a, b = self.meta["splits"][split]
        return slice(a, b)

    def input(self, split=None):
        return self._x[self._slice(split)]

    def target(self, gain, split=None):
        key = f"{float(gain):.2f}"
        if key not in self._y:
            self._y[key] = self._read(self.meta["targets"][key])
        return self._y[key][self._slice(split)]

    def sweep(self):
        s = self.meta["sweep"]
        a, b = s["input_range"]
        curve = np.linspace(s["gain_start"], s["gain_end"], b - a).astype(np.float32)
        return self._x[a:b], curve, self._read(s["file"])
