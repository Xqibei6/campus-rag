"""BGE-M3 dense encoder. Use the local checkpoint only, without remote code."""

from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

MODEL_DIR = Path("models/bge-m3")
REVISION = "5617a9f61b028005a4858fdac845db406aefb181"
DIMENSION = 1024


def normalize_cls(hidden: torch.Tensor) -> np.ndarray:
    """Pool the first token of each sequence, then normalize each vector separately."""
    cls = hidden[:, 0, :].float()
    lengths = torch.linalg.vector_norm(cls, dim=1, keepdim=True)
    if not torch.isfinite(lengths).all() or (lengths == 0).any():
        raise ValueError("模型输出了零向量或非有限值")
    return (cls / lengths).cpu().numpy()


class DenseEncoder:
    def __init__(self, model_dir: Path = MODEL_DIR, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        self.model = AutoModel.from_pretrained(
            model_dir, local_files_only=True, weights_only=True,
        ).to(self.device).eval()
        if self.model.config.hidden_size != DIMENSION:
            raise ValueError("模型维度与 BGE-M3 不符")

    @torch.inference_mode()
    def encode(self, texts: list[str], batch_size: int = 8) -> np.ndarray:
        if batch_size <= 0:
            raise ValueError("batch_size 必须大于 0")
        if not texts or any(not text.strip() for text in texts):
            raise ValueError("输入至少一条文本，且每条都不能为空")
        result = []
        for start in range(0, len(texts), batch_size):
            inputs = self.tokenizer(
                texts[start:start + batch_size], padding=True, truncation=False, return_tensors="pt"
            )
            if inputs.input_ids.shape[1] > 8192:
                raise ValueError("输入超过 8192 tokens，请重新切块")
            output = self.model(**inputs.to(self.device))
            result.append(normalize_cls(output.last_hidden_state))
        return np.concatenate(result)
