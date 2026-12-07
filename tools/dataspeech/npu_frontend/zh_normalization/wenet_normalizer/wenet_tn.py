import logging
from ..base_normalizer import Normalizers


class WeNet(Normalizers):
    def __init__(self) -> None:
        super().__init__()
        try:
            from tn.chinese.normalizer import Normalizer

            self.tn = Normalizer(remove_interjections=False, overwrite_cache=True)
        except ImportError:
            logging.warning(
                "WeTextProcessing not installed, consider install it by 'pip install WeTextProcessing'"
            )

    def _normalize(self, text):
        return self.tn.normalize(text)
