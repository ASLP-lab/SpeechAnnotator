from abc import abstractmethod
from autoregistry import Registry


class G2Ps(Registry):
    def __init__(self, model_path=None) -> None:
        super().__init__()

    @abstractmethod
    def _get_predictions(self, text, feature=None):
        """
        text: str
        feature: Tensor[len(text)+2,dim]

        return: List[phone] !! assert len(return)==len(text)

        NOTE: 如果是标点符号等不存在拼音的字符 用None进行表示
        NOTE: feature长度的+2代表开头的[CLS]和末尾的[SEP]
        """
        pass

    def __call__(self, text, feature=None):
        phones = self._get_predictions(text, feature)
        assert len(text) == len(phones)
        return phones
