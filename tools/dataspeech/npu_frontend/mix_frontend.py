# Copyright (c) 2021 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import re
from typing import Dict, List, Iterator
import itertools
import unicodedata
import logging

import numpy as np

from .en_frontend import EnFrontend
from .zh_frontend import Frontend
from .xml_processor import MixTextProcessor
from .resource_manager import change_res
from .phoneset import phone2id, id2phone


class MixFrontend:
    def __init__(
        self,
        zh_g2p_model="blstm",
        zh_normalizer="wenet",
        zh_rhythm="blstm",
        zh_feature="bert",
        phone_vocab_path=None,
        resource_dir=None,
    ):
        if resource_dir:
            change_res(resource_dir)
        self.zh_frontend = Frontend(
            g2p_model=zh_g2p_model,
            normalizer=zh_normalizer,
            rhythm=zh_rhythm,
            extractor=zh_feature,
        )
        self.en_frontend = EnFrontend()
        if phone_vocab_path:
            self.sp_id = self.zh_frontend.vocab_phones["sp"]
            self.sp_id_numpy = np.array([self.sp_id])

    def is_chinese(self, char):
        # if char >= "\u4e00" and char <= "\u9fa5":
        """
        http://www.unicode.org/versions/Unicode5.0.0/ch12.pdf

        Block                                   Range       Comment
        CJK Unified Ideographs                  4E00-9FFF   Common
        CJK Unified Ideographs Extension A      3400-4DBF   Rare
        CJK Unified Ideographs Extension B      20000-2A6DF Rare, historic
        CJK Unified Ideographs Extension C      2A700–2B73F Rare, historic
        CJK Unified Ideographs Extension D      2B740–2B81F Uncommon, some in current use
        CJK Unified Ideographs Extension E      2B820–2CEAF Rare, historic
        CJK Compatibility Ideographs            F900-FAFF   Duplicates, unifiable variants,
                                                            corporate characters
        CJK Compatibility Ideographs Supplement 2F800-2FA1F Unifiable variants
        """
        return unicodedata.name(char).startswith("CJK")

    def is_alphabet(self, char):
        """
        https://en.wikipedia.org/wiki/Basic_Latin_(Unicode_block)
        u0041-\u005A : A - Z
        u0061-\u007A : a - z
        """
        if ("\u0041" <= char <= "\u005a") or ("\u0061" <= char <= "\u007a"):
            return True
        else:
            return False

    def is_punctuation_char(x):
        """Checks whether x is a punctuation character.

        Reference:
            https://github.com/google-research/bert/blob/master/tokenization.py

        We treat all non-letter/number ASCII as punctuation. Characters such as "^",
        "$", and "`" are not in the Unicode Punctuation class but we treat them as
        punctuation anyways, for consistency.
        """
        if not isinstance(x, str) or len(x) != 1:
            return False

        cp = ord(x)
        if (
            (cp >= 33 and cp <= 47)
            or (cp >= 58 and cp <= 64)
            or (cp >= 91 and cp <= 96)
            or (cp >= 123 and cp <= 126)
        ):
            return True

        return unicodedata.category(x).startswith("P")
    
    def get_char2phone(self,sentence: str, compat=False) -> Iterator[tuple[str, str]]:
        segments = self.get_segment(sentence)
        print(segments)
        for content, lang in segments:
            if content != "":
                if lang == "en":
                    # yield self.en_frontend.phoneticize(content, compat=compat)
                    raise ValueError("Unsupported English")
                else:
                    # for seg in 
                    self.zh_frontend.get_char2phone(content, compat=compat)
                        #yield seg
                    #    print(seg)
        print('end')
    
    def get_segment(self, text: str) -> Iterator[tuple[str, str]]:
        # sentence --> [ch_part, en_part, ch_part, ...]
        types = []
        first_ch = True
        temp_seg = ""
        temp_lang = ""

        # Determine the type of each character. type: blank, chinese, alphabet, number, unk and point.
        for ch in text:
            if self.is_chinese(ch):
                types.append("zh")
            elif self.is_alphabet(ch):
                types.append("en")
            else:
                types.append("other")

        assert len(types) == len(text)

        for i, typ in enumerate(types):
            # find the first char of the seg
            if first_ch:
                temp_lang = typ
                first_ch = False
            # if first char is 'other'
            elif temp_lang == "other" and typ != "other":
                temp_lang = typ
            # Lang switch
            elif typ != "other" and temp_lang != typ:
                yield (temp_seg, temp_lang)
                temp_seg = ""
                temp_lang = typ
            temp_seg += text[i]

        yield (temp_seg, temp_lang)

    def _text_process(self, sentence: str) -> List[str]:
        """1. 添加SSML支持，先列出 文字 和 <say-as>标签内容，
        然后添加到tmpSegments数组里
        """
        d_inputs = MixTextProcessor.get_dom_split(sentence)
        tmpSegments = []
        for instr in d_inputs:
            """暂时只支持 say-as"""
            if instr.lower().startswith("<say-as"):
                tmpSegments.append((instr, "zh"))
            else:
                tmpSegments.extend(self.get_segment(instr))
        """ 2. 把zh的merge到一起，避免合成结果中间停顿
        """
        segments = []
        currentSeg = ["", ""]
        for seg in tmpSegments:
            if seg[1] == "en" or seg[1] == "other":
                if currentSeg[0] == "":
                    segments.append(seg)
                else:
                    currentSeg[0] = "<speak>" + currentSeg[0] + "</speak>"
                    segments.append(tuple(currentSeg))
                    segments.append(seg)
                    currentSeg = ["", ""]
            else:
                if currentSeg[0] == "":
                    currentSeg[0] = seg[0]
                    currentSeg[1] = seg[1]
                else:
                    currentSeg[0] = currentSeg[0] + seg[0]
        if currentSeg[0] != "":
            currentSeg[0] = "<speak>" + currentSeg[0] + "</speak>"
            segments.append(tuple(currentSeg))

        return segments

    def get_phonemes(self, sentence: str, compat=False, streaming=False, as_id=False):
        if "\n" in sentence or "\t" in sentence:
            raise ValueError("Unsupported control sequence \\n or \\t")
        if as_id and compat:
            raise NotImplementedError(
                "Get id is not supported with compat mode, please use phone table in nice instead."
            )
        it = self._get_phonemes_streaming_withsil(sentence, compat)
        if as_id:

            def to_id_iter(phone_iter):
                for i in phone_iter:
                    yield self.p2id(i)

            it = to_id_iter(it)
        if streaming:
            return it
        else:
            return sum(it, [])

    def _get_phonemes_streaming_withsil(
        self,
        sentence: str,
        compat=False,
    ):
        it = self._get_phonemes_streaming(sentence, compat)
        sil = [("sil", 0, "S", 3)] if compat else ["sil"]
        mem = None
        for i in it:
            if mem is None:
                mem = sil + i
                continue
            yield mem
            mem = i
        if mem is None:
            logging.warning(f"Probably empty sentence {sentence}, return sil only.")
            yield sil + sil
        else:
            yield mem + sil

    def _get_phonemes_streaming(
        self,
        sentence: str,
        compat: bool = False,
    ):
        segments = self.get_segment(sentence)
        for content, lang in segments:
            if content != "":
                if lang == "en":
                    yield self.en_frontend.phoneticize(content, compat=compat)
                else:
                    for seg in self.zh_frontend.get_phonemes(content, compat=compat):
                        yield seg

    @staticmethod
    def p2id(phone_list):
        return [phone2id[phone] for phone in phone_list]

    @staticmethod
    def id2p(id_list):
        return [id2phone[i] for i in id_list]
