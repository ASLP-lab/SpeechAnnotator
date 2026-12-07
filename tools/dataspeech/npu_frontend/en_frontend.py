# Copyright (c) 2020 PaddlePaddle Authors. All Rights Reserved.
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
from typing import List

import numpy as np
import nltk

from .resource_manager import find_res, change_res

from .punctuation import get_punctuations
from .vocab import Vocab
from .zh_normalization import Normalizers

# discard opencc untill we find an easy solution to install it on windows
# from opencc import OpenCC


class EnFrontend:
    """Normalize the input text sequence and convert into pronunciation id sequence."""

    def __init__(self, resource_dir=None):
        if resource_dir:
            change_res(resource_dir)
        from .en_g2p.g2p import ensure_nltk_resources

        ensure_nltk_resources()
        from .en_g2p import G2p

        self.backend = G2p()
        self.phonemes = list(self.backend.phonemes)
        self.punctuations = get_punctuations("en")
        self.vocab = Vocab(
            self.phonemes + self.punctuations,
            start_symbol=None,
            end_symbol=None,
        )
        self.punc = "：，；。？！“”‘’':,;.?!"

    def phoneticize(self, sentence, compat=False):
        """Normalize the input text sequence and convert it into pronunciation sequence.
        Args:
            sentence (str): The input text sequence.
        Returns:
            List[str]: The list of pronunciation sequence.
        """

        phonemes = [
            tok if not tok[-1].isdigit() else tok[:-1]
            for tok in self.backend(sentence)
            if tok.strip() in self.phonemes
        ]
        if compat:
            phonemes = [(pho, 0, "S", 0) for pho in phonemes]
        return phonemes

    def numericalize(self, phonemes):
        """Convert pronunciation sequence into pronunciation id sequence.
        Args:
            phonemes (List[str]): The list of pronunciation sequence.
        Returns:
            List[int]: The list of pronunciation id sequence.
        """
        ids = [self.vocab.lookup(item) for item in phonemes if item in self.vocab.stoi]
        return ids

    def reverse(self, ids):
        """Reverse the list of pronunciation id sequence to a list of pronunciation sequence.
        Args:
            ids (List[int]): The list of pronunciation id sequence.
        Returns:
            List[str]: The list of pronunciation sequence.
        """
        return [self.vocab.reverse(i) for i in ids]

    def __call__(self, sentence):
        """Convert the input text sequence into pronunciation id sequence.
        Args:
            sentence(str): The input text sequence.
        Returns:
            List[str]: The list of pronunciation id sequence.
        """
        return self.numericalize(self.phoneticize(sentence))

    @property
    def vocab_size(self):
        """Vocab size."""
        return len(self.vocab)
