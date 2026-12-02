import re
from abc import abstractmethod
from autoregistry import Registry


class RhythmPredictors(Registry):
    def __init__(self):
        punc_rhy = [
            "“”‘’'\"",  # sp1
            ",，、：；:;",  # sp2
            ".?!。？！",  # sp3
        ]
        self.punc_rhy = {}
        for i, puncs in enumerate(punc_rhy):
            for p in puncs:
                self.punc_rhy[p] = i + 1
        self.rhys = list(range(1, 5))

    def _clean_text(self, text):
        text = text.lower()
        text = re.sub("[^A-Za-z0-9\u4e00-\u9fa5]", "", text)
        return text

    def get_rhy_phone(self, index):
        return f"sp{index}" if index is not None else "nan"

    def get_punc_rhy(self, punc):
        if punc in self.punc_rhy:
            return self.punc_rhy[punc]
        else:
            return 0

    @abstractmethod
    def _get_prediction(self, text, feature=None):
        """
        text: str
        feature: Tensor[len(text)+2,dim]

        return: List[int] !! assert len(return)==len(text)

        NOTE: feature长度的+2代表开头的[CLS]和末尾的[SEP]
        """
        pass

    def assign_sp_to_punc(self, text, pred_rhy):
        pass

    def __call__(self, text, feature=None):
        rhys = self._get_prediction(text, feature)
        assert len(rhys) == len(text)
        assert all([rhy == 0 or rhy in self.rhys for rhy in rhys])
        return rhys
