import logging
from pypinyin import load_phrases_dict
from pypinyin import load_single_dict
from pypinyin_dict.phrase_pinyin_data import large_pinyin

from ..base_g2p import G2Ps
from ...resource_manager import find_res


class G2PW(G2Ps):
    def __init__(self, model_path="zh_g2p/G2PWModel") -> None:
        super().__init__(None)
        self._init_pypinyin()
        try:
            from g2pM import G2pM
            from g2pw import G2PWConverter

            self.g2pM_model = G2pM()
            self.g2pW_model = G2PWConverter(
                model_dir=find_res(model_path),
                style="pinyin",
                enable_non_tradional_chinese=True,
            )
        except ImportError:
            logging.warning("g2pM or g2pw not installed, consider install it.")

    def _init_pypinyin(self):
        """
        Load pypinyin G2P module.
        """
        large_pinyin.load()
        load_phrases_dict(
            {
                "开户行": [["ka1i"], ["hu4"], ["hang2"]],
                "发卡行": [["fa4"], ["ka3"], ["hang2"]],
                "放款行": [["fa4ng"], ["kua3n"], ["hang2"]],
                "茧行": [["jia3n"], ["hang2"]],
                "行号": [["hang2"], ["ha4o"]],
                "各地": [["ge4"], ["di4"]],
                "借还款": [["jie4"], ["hua2n"], ["kua3n"]],
                "时间为": [["shi2"], ["jia1n"], ["we2i"]],
                "为准": [["we2i"], ["zhu3n"]],
                "色差": [["se4"], ["cha1"]],
                "嗲": [["dia3"]],
                "呗": [["bei5"]],
                "不": [["bu4"]],
                "咗": [["zuo5"]],
                "嘞": [["lei5"]],
                "掺和": [["chan1"], ["huo5"]],
            }
        )
        # 调整字的拼音顺序
        load_single_dict({ord("地"): "de,di4"})

    def _get_predictions(self, text, features=None):
        try:
            pinyins = self.g2pW_model(text)[0]
        except Exception:
            # g2pW 模型采用繁体输入，如果有cover不了的简体词，采用g2pM预测
            print("[%s] not in g2pW dict,use g2pM" % text)
            pinyins = self.g2pM_model(text, tone=True, char_split=False)
        return pinyins
