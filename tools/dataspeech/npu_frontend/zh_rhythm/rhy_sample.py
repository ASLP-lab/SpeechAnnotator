from .base_rhythm import RhythmPredictors
import random


class SampleRhythm(RhythmPredictors):
    def _get_prediction(self, text, feature=None):
        return [random.choice([0, 1]) for i in range(len(text))]
