# Release adaptation: inference-only packaging and portable resource paths.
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
import os
import re
from operator import itemgetter
from typing import Dict, List, Tuple, Iterator

import jieba
import tempfile

jieba.dt.tmp_dir = tempfile.mkdtemp()
import jieba.posseg as psg
import numpy as np

from pypinyin import load_phrases_dict
from pypinyin import load_single_dict
from pypinyin_dict.phrase_pinyin_data import large_pinyin

from .resource_manager import change_res
from .generate_lexicon import generate_lexicon
from .tone_sandhi import ToneSandhi
from .zh_g2p import Polyphonic
from .xml_processor import MixTextProcessor
from .zh_rhythm import RhythmPredictors
from .zh_g2p import G2Ps
from .zh_feature_extractor import Extractors
from .zh_normalization import Normalizers

INITIALS = [
    "b",
    "p",
    "m",
    "f",
    "d",
    "t",
    "n",
    "l",
    "g",
    "k",
    "h",
    "zh",
    "ch",
    "sh",
    "r",
    "z",
    "c",
    "s",
    "j",
    "q",
    "x",
]
INITIALS += ["y", "w", "sp", "spl", "spn", "sil"]

# 0 for None, 5 for neutral
TONES = ["0", "1", "2", "3", "4", "5"]


def intersperse(lst, item):
    result = [item] * (len(lst) * 2 + 1)
    result[1::2] = lst
    return result


def insert_after_character(lst, item):
    """
    inset `item` after finals.
    """
    result = [item]

    for phone in lst:
        result.append(phone)
        if phone not in INITIALS:
            # finals has tones
            # assert phone[-1] in "12345"
            result.append(item)

    return result


class Frontend:
    def __init__(
        self,
        g2p_model="blstm",
        normalizer="wenet",
        extractor="bert",
        rhythm="blstm",
        resource_dir=None,
    ):
        if resource_dir:
            change_res(resource_dir)
        self.punc = "、：，；。？！“”‘’':,;.?!\""
        self.rhy_phns = ["sp1", "sp2", "sp3", "sp4"]

        self.vocab_phones = {}
        self.vocab_tones = {}

        # SSML
        self.mix_ssml_processor = MixTextProcessor()
        # tone sandhi
        self.tone_modifier = ToneSandhi()
        # TN
        self.text_normalizer = Normalizers[normalizer]()

        # Feature Extractor
        self.feature_extractor = Extractors[extractor]()

        # prosody
        self.rhy_predictor = RhythmPredictors[rhythm]()

        # g2p
        self.g2p = G2Ps[g2p_model]()
        self.corrector = Polyphonic()
        self.pinyin2phone = generate_lexicon(with_tone=True, with_erhua=False)

    def _init_pypinyin(self):
        """
        Load pypinyin G2P module.
        """
        large_pinyin.load()
        load_phrases_dict(self.phrases_dict)
        # 调整字的拼音顺序
        load_single_dict({ord("地"): "de,di4"})

    def _split_pinyin(self, pinyin):
        pinyin = pinyin.replace("u:", "v")

        initial_final_list = self.pinyin2phone[pinyin].split(" ")
        if len(initial_final_list) == 2:
            return initial_final_list
        elif len(initial_final_list) == 1:
            return ("nan", initial_final_list[0])

    def _tokenize(self, segment: str, with_erhua: bool = False):
        # remove all English words in the sentence
        seg = re.sub("[a-zA-Z]+", "", segment)
        feature = self.feature_extractor(seg)
        all_rhys = self.rhy_predictor(seg, feature=feature)
        all_pinyins = self.g2p(seg, feature=feature)
        assert len(seg) == len(all_rhys) == len(all_pinyins)
        seg_cut = psg.lcut(seg)
        seg_cut = self.tone_modifier.pre_merge_for_modify(seg_cut)
        word_num = 0
        seg_initials = []
        seg_finals = []
        seg_puncs = []
        seg_rhys = []
        seg_tags = []
        for word, pos in seg_cut:
            word_len = len(word)
            initials, finals = [], []
            if pos == "eng":
                raise ValueError(f"Unexpected English {word=}")
            word_pinyins = all_pinyins[word_num : word_num + word_len]
            word_rhys = all_rhys[word_num : word_num + word_len]
            if word in self.punc:
                assert word_len == 1
                word_num += word_len
                if len(seg_puncs) == 0:
                    continue
                seg_puncs[-1] = word
                continue
            word_pinyins = self.corrector.correct_pronunciation(word, word_pinyins)
            for phone in word_pinyins:
                if phone is None:
                    initial, final = "nan", "nan"
                else:
                    initial, final = self._split_pinyin(phone)
                initials.append(initial)
                finals.append(final)
            finals = self.tone_modifier.modified_tone(word, pos, finals)
            if with_erhua:
                initials, finals, word_rhys = self.tone_modifier.merge_erhua(
                    initials, finals, word, pos, word_rhys
                )
            word_num += len(finals)
            seg_initials.extend(initials)
            seg_finals.extend(finals)
            seg_puncs.extend(["nan"] * len(finals))
            seg_rhys.extend(word_rhys)
            seg_tags.extend(
                ["B"] + ["M"] * (len(finals) - 2) + ["E"]
                if len(finals) >= 2
                else ["S"] * len(finals)
            )

        assert (
            len(seg_initials)
            == len(seg_finals)
            == len(seg_puncs)
            == len(seg_rhys)
            == len(seg_tags)
        ), f"{len(seg_initials)} == {len(seg_finals)} == {len(seg_puncs)} == {len(seg_rhys)} == {len(seg_tags)}"
        return seg_initials, seg_finals, seg_puncs, seg_rhys, seg_tags

    # if merge_sentences, merge all sentences into one phone sequence
    def _g2p(
        self,
        sentences: List[str],
        with_erhua: bool = False,
        compat: bool = False,
    ) -> Iterator[List[Tuple[str, int, str, int]]]:
        """
        Return: list of list phonemes.
            Iterator[['w', 'o3', 'm', 'en2', 'sp'], ...]
        """

        # split by punctuation
        for seg in sentences:
            if len(seg.strip()) == 0:
                continue
            seg_initials, seg_finals, seg_puncs, seg_rhys, seg_tags = self._tokenize(
                seg, with_erhua
            )
            seg_phones = []
            for initial, final, punc, rhy, tag in zip(
                seg_initials, seg_finals, seg_puncs, seg_rhys, seg_tags
            ):
                cur_rhy = 0
                if punc != "nan":
                    cur_rhy = self.rhy_predictor.get_punc_rhy(punc)
                elif rhy != 0:
                    cur_rhy = rhy
                if initial != "nan":
                    seg_phones.append(
                        initial
                        if not compat
                        else (initial, int(final[-1]), tag, cur_rhy)
                    )
                if final != "nan":
                    seg_phones.append(
                        final
                        if not compat
                        else (final[:-1], int(final[-1]), tag, cur_rhy)
                    )
                if punc != "nan" and compat:
                    seg_phones.append((punc, 0, "S", cur_rhy))
                elif cur_rhy >= 3:
                    seg_phones.append(
                        self.rhy_predictor.get_rhy_phone(cur_rhy)
                        if not compat
                        else ("sp", 0, "S", cur_rhy)
                    )
                elif cur_rhy != 0 and not compat:
                    seg_phones.append(self.rhy_predictor.get_rhy_phone(cur_rhy))

            yield seg_phones

    def _get_phone_tone(
        self, phonemes: List[str], get_tone_ids: bool = False
    ) -> List[List[str]]:
        """
        Get tone from phonemes.
        """
        phones = []
        tones = []
        if get_tone_ids and self.vocab_tones:
            for full_phone in phonemes:
                # split tone from finals
                match = re.match(r"^(\w+)([012345])$", full_phone)
                if match:
                    phone = match.group(1)
                    tone = match.group(2)
                    # if the merged erhua not in the vocab
                    # assume that the input is ['iaor3'] and 'iaor' not in self.vocab_phones, we split 'iaor' into ['iao','er']
                    # and the tones accordingly change from ['3'] to ['3','2'], while '2' is the tone of 'er2'
                    if (
                        len(phone) >= 2
                        and phone != "er"
                        and phone[-1] == "r"
                        and phone not in self.vocab_phones
                        and phone[:-1] in self.vocab_phones
                    ):
                        phones.append(phone[:-1])
                        tones.append(tone)
                        phones.append("er")
                        tones.append("2")
                    else:
                        phones.append(phone)
                        tones.append(tone)
                else:
                    # initals with 0 tone.
                    phones.append(full_phone)
                    tones.append("0")
        else:
            for phone in phonemes:
                # if the merged erhua not in the vocab
                # assume that the input is ['iaor3'] and 'iaor' not in self.vocab_phones, change ['iaor3'] to ['iao3','er2']
                if (
                    len(phone) >= 3
                    and phone[:-1] != "er"
                    and phone[-2] == "r"
                    and phone not in self.vocab_phones
                    and (phone[:-2] + phone[-1]) in self.vocab_phones
                ):
                    phones.append((phone[:-2] + phone[-1]))
                    phones.append("er2")
                else:
                    phones.append(phone)

        return phones, tones

    def get_phonemes(
        self,
        sentence: str,
        with_erhua: bool = False,
        compat: bool = False,
    ) -> List[List[str]]:
        """
        Main function to do G2P
        """
        # TN & Text Segmentation
        sentences = self.text_normalizer.normalize(sentence)
        # Prosody & WS & g2p & tone sandhi
        phonemes = self._g2p(
            sentences,
            with_erhua=with_erhua,
            compat=compat,
        )
        return phonemes

    def get_char2phone(
        self,
        sentence: str,
        with_erhua: bool = False,
        compat: bool = False,
    ) -> List[List[str]]:
        sentences = self.text_normalizer.normalize(sentence)
        char2phone = []
        for seg in sentences:
            if len(seg.strip()) == 0:
                continue
            seg_initials, seg_finals, seg_puncs, seg_rhys, seg_tags = self._tokenize(
                seg, with_erhua
            )
            seg_phones = []
            #print(seg)
            
            for initial, final, punc, rhy, tag in zip(
                seg_initials, seg_finals, seg_puncs, seg_rhys, seg_tags
            ):
                #print(initial, final, punc)
                #print(rhy)
                cur_rhy = 0
                cnt = 0
                if punc != "nan":
                    cur_rhy = self.rhy_predictor.get_punc_rhy(punc)
                elif rhy != 0:
                    cur_rhy = rhy
                
                if initial != "nan":
                    cnt += 1
                if final != "nan":
                    cnt += 1
                #if punc != "nan" :
                    # seg_phones.append((punc, 0, "S", cur_rhy))
                if punc == 'nan' and cur_rhy >= 3:
                #if rhy == 3:
                    cnt +=1
                #print(cnt)
                char2phone.append(cnt)
                if punc != "nan":
                    # if self.rhy_predictor.get_punc_rhy(punc) == 3:
                    #     char2phone.append(2)
                    # else:
                    char2phone.append(1)
        #print(sentence)     
        return sentences,char2phone

# if __name__ == '__main__"':
#     from npu_frontend.zh_frontend import Frontend
#     zh_frontend = Frontend(
#         normalizer='npu',
#     )
#     zh_frontend.get_char2phone("听到叫声，那女子率先转过头来")
