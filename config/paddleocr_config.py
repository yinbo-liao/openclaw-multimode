"""Centralized PaddleOCR configuration with presets."""

from pydantic import BaseModel, Field
from typing import Optional, Literal


class PaddleOCRConfig(BaseModel):
    """PaddleOCR runtime configuration."""

    # Model Selection
    det_model_name: Literal[
        "ch_PP-OCRv4_det",
        "en_PP-OCRv4_det",
        "ml_PP-OCRv3_det",
    ] = Field(default="ch_PP-OCRv4_det")

    rec_model_name: Literal[
        "ch_PP-OCRv4_rec",
        "en_PP-OCRv4_rec",
        "japan_PP-OCRv3_rec",
        "korean_PP-OCRv3_rec",
        "chinese_cht_PP-OCRv3_rec",
    ] = Field(default="ch_PP-OCRv4_rec")

    cls_model_name: str = Field(default="ppocr_mobile_v2.0_cls")

    # Runtime Settings
    use_gpu: bool = Field(default=False)
    gpu_id: int = Field(default=0)
    enable_mkldnn: bool = Field(default=True)
    use_tensorrt: bool = Field(default=False)
    precision: Literal["fp32", "fp16", "int8"] = Field(default="fp32")

    # Detection Parameters
    det_limit_side_len: int = Field(default=960)
    det_db_thresh: float = Field(default=0.3)
    det_db_box_thresh: float = Field(default=0.6)
    det_db_unclip_ratio: float = Field(default=1.5)
    use_dilation: bool = Field(default=False)

    # Recognition Parameters
    rec_batch_num: int = Field(default=6)
    max_text_length: int = Field(default=25)
    rec_char_dict_path: Optional[str] = None

    # Quality Filtering
    drop_score: float = Field(default=0.5)
    return_word_box: bool = Field(default=False)

    # Performance
    use_mp: bool = Field(default=False)
    total_process_num: int = Field(default=1)

    model_config = {"env_prefix": "PADDLEOCR_"}


# Predefined configurations for common scenarios
PRESETS = {
    "speed": PaddleOCRConfig(
        det_model_name="ch_PP-OCRv4_det",
        rec_model_name="ch_PP-OCRv4_rec",
        det_limit_side_len=640,
        drop_score=0.3,
        rec_batch_num=8,
    ),
    "accuracy": PaddleOCRConfig(
        det_model_name="ch_PP-OCRv4_det",
        rec_model_name="ch_PP-OCRv4_rec",
        det_limit_side_len=1280,
        drop_score=0.7,
        use_dilation=True,
    ),
    "gpu_fast": PaddleOCRConfig(
        use_gpu=True,
        use_tensorrt=True,
        precision="fp16",
        rec_batch_num=12,
    ),
    "mobile": PaddleOCRConfig(
        det_model_name="ch_PP-OCRv4_det",
        rec_model_name="ch_PP-OCRv4_rec",
        det_limit_side_len=480,
        drop_score=0.3,
    ),
}
