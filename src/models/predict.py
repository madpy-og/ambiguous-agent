"""Memuat model IndoBERT terlatih dan melakukan prediksi multi-label."""

from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.data.prepare import load_config


class AmbiguityPredictor:
    """Wrapper inferensi untuk model IndoBERT multi-label (vague, ambigu)."""

    def __init__(
        self,
        model_dir: str | Path | None = None,
        threshold: float | None = None,
        max_length: int | None = None,
        device: str | None = None,
    ) -> None:
        cfg = load_config()
        seed = cfg["training"]["seed"]
        default_dir = Path(cfg["paths"]["models_dir"]) / f"indobert_seed{seed}"

        self.model_dir = Path(model_dir) if model_dir else default_dir
        self.threshold = float(threshold if threshold is not None else cfg["training"]["threshold"])
        self.max_length = int(max_length if max_length is not None else cfg["model"]["max_length"])
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_dir).to(
            self.device
        )
        self.model.eval()

    @torch.no_grad()
    def predict(self, kalimat: str) -> dict[str, object]:
        """Prediksi probabilitas dan label biner (vague, ambigu) untuk satu kalimat."""
        enc = self.tokenizer(
            kalimat,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        inputs = {k: v.to(self.device) for k, v in enc.items()}
        logits = self.model(**inputs).logits
        probs = torch.sigmoid(logits)[0].cpu().tolist()

        prob_vague = round(float(probs[0]), 4)
        prob_ambigu = round(float(probs[1]), 4)
        return {
            "vague": prob_vague >= self.threshold,
            "ambigu": prob_ambigu >= self.threshold,
            "prob_vague": prob_vague,
            "prob_ambigu": prob_ambigu,
        }
