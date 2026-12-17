import numpy as np

from inference import VesuviusPredictor


class EnsembleVesuviusPredictor:
    def __init__(self, checkpoint_paths, weights=None, threshold=0.5):
        self.predictors = [VesuviusPredictor(p) for p in checkpoint_paths]
        w = np.ones(len(self.predictors)) if weights is None else np.asarray(weights, dtype=float)
        self.weights = w / w.sum()  # normalise so the result stays in [0, 1]
        self.threshold = threshold

    def predict_proba(self, volume: np.ndarray) -> np.ndarray:
        probs = None
        for w, predictor in zip(self.weights, self.predictors):
            p = predictor.predict_proba(volume) * float(w)  # float(): keep float32
            probs = p if probs is None else probs + p
        return probs  # (D, H, W) float32, weighted mean probability

    def __call__(self, volume: np.ndarray) -> np.ndarray:
        return (self.predict_proba(volume) > self.threshold).astype(np.uint8)