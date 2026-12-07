from abc import abstractmethod
from autoregistry import Registry


class Extractors(Registry):
    @abstractmethod
    def __init__(self, model_path=None) -> None:
        pass

    @abstractmethod
    def _extract(self, text):
        """
        text: str

        return Tensor[T,D]
        """
        pass

    def __call__(self, text):
        """
        text: str

        return Tensor[T+2,D]

        NOTE: +2 是BERT的[CLS]和[SEP]，如果没有，就用零向量代替
        """
        feat = self._extract(text)
        assert len(feat) == len(text) + 2, f"{feat.shape} {len(text)} {text}"
        return feat
