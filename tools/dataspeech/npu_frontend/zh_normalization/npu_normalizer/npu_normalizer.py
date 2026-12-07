import logging
from ..base_normalizer import Normalizers
from ...resource_manager import find_res


class NPU(Normalizers):
    def __init__(self) -> None:
        super().__init__()
        import sys

        try:
            base_dir = find_res("zh_normalizer/npu")

            sys.path.append(base_dir)
            import npu_normal

            self.tn = npu_normal.NPUNormalizer(
                base_dir + "/special_normalize_text",
                base_dir + "/place_dict",
                base_dir + "/measure_dict",
                base_dir + "/symbol.json",
                base_dir + "/trad2simp",
            )
        except ImportError as e:
            logging.warning(
                f"Cannot load NPUNormalizer: {e}. "
                f"Resource dir: {base_dir}, check .so file matches python version."
            )
            self.tn = None

    def _normalize(self, text):
        if self.tn is None:
            return text
        return self.tn.normalize(text)
