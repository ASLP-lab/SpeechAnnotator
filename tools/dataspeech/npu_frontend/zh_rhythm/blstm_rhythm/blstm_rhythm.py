# Release adaptation: inference-only packaging and portable resource paths.
from pathlib import Path

import onnxruntime as ort
import numpy as np
from ..base_rhythm import RhythmPredictors
from ...resource_manager import find_res


class Blstm(RhythmPredictors):
    def __init__(self):
        super().__init__()
        onnx_model_path = find_res("zh_rhythm/blstm/model.onnx")
        self.ort_session = ort.InferenceSession(onnx_model_path)

    def _get_prediction(self, text, feature=None):
        word_embedding = feature
        word_embedding = np.expand_dims(word_embedding, 0)
        src_len = word_embedding.shape[1]
        sample_input = {
            "word_embedding": word_embedding.astype(np.float32),
            # "src_len": np.array([src_len]).astype(np.int64),
        }

        # Run inference with ONNX Runtime
        output = self.ort_session.run(None, sample_input)
        tag = np.argmax(np.squeeze(output, 0), -1)[0][1:-1]
        tag[tag == 4] = 0

        # res = []
        # for ta, te in zip(tag, text):
        #     res.append(te)
        #     if ta != 0:
        #         res.append(f"#{ta}")
        # print("".join(res))
        return tag.tolist()
