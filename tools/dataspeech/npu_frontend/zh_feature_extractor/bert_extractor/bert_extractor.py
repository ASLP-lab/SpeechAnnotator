from transformers import BertTokenizer
import onnxruntime
from ..base_feat_extractor import Extractors
from ...resource_manager import find_res


class Bert(Extractors):
    def __init__(self, model_path="zh_feature_extractor/bert") -> None:
        super().__init__(model_path)
        model_path = find_res("zh_feature_extractor/bert")
        self.tokenizer = BertTokenizer.from_pretrained(model_path)
        self.model = onnxruntime.InferenceSession(model_path + "/model.onnx")

    def _extract(self, text):
        """
        text: str

        return Tensor[T,D]
        """
        return self.model.run(
            output_names=["last_hidden_state"],
            input_feed=dict(self.tokenizer(text, return_tensors="np")),
        )[0][0]
