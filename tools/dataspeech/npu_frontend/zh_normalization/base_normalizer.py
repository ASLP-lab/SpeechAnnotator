from abc import abstractmethod
import re
from typing import List


from autoregistry import Registry


SENTENCE_SPLITORS = [re.compile(x) for x in [r"([：；。？！;?!][”’]?)"]]


class Normalizers(Registry):
    def __init__(self) -> None:
        super().__init__()

    @staticmethod
    def _split(text: str) -> List[str]:
        """Split long text into sentences with sentence-splitting punctuations.
        Args:
            text (str): The input text.
        Returns:
            List[str]: Sentences.
        """
        # Only for pure Chinese here

        text = text.replace(" ", ",")
        # 过滤掉特殊字符
        text = re.sub(r"[——<=>#&@“”^_|…\\《》【】{}()（）「」『』\[\]]", "", text)

        for spliter in SENTENCE_SPLITORS:
            text = spliter.sub(r"\1\n", text)
        text = re.sub(r'[\.·"]{2,}', ",", text)
        text = re.sub(r"[·：:~]", ",", text)
        text = text.strip()
        sentences = [sentence.strip() for sentence in re.split(r"\n+", text)]
        return sentences

    @abstractmethod
    def _normalize(self, text):
        pass

    def normalize(self, text):
        sent = self._normalize(text)
        sentences = self._split(sent)
        return sentences
