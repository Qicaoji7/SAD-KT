"""COCO dataset adapter that retains age and anatomical-site metadata."""

import math

from mmdet.datasets import CocoDataset
from mmdet.registry import DATASETS


@DATASETS.register_module()
class SADKTCocoDataset(CocoDataset):
    """COCO detection data with ``age_years``, ``site``, and patient ID."""

    METAINFO = {"classes": ("fracture",), "palette": [(0, 127, 255)]}

    def parse_data_info(self, raw_data_info: dict) -> dict:
        data_info = super().parse_data_info(raw_data_info)
        image_info = raw_data_info["raw_img_info"]
        age = image_info.get("age_years")
        data_info["age_years"] = math.nan if age is None else float(age)
        data_info["site"] = image_info.get("site")
        data_info["patient_id"] = str(image_info.get("patient_id", ""))
        return data_info
