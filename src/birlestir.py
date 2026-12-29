"""Bir LoRA adaptörünü temel modele birleştirip tam modeli kaydeder (vLLM/HF değerlendirmesi için).

    python -m src.birlestir --model Qwen/Qwen3.5-0.8B-Base --adaptor adaptorler/tum_t0/adaptor --cikti modeller/tum_t0/birlesik
Birleştirme float32'de yapılır, sonuç bf16 kaydedilir (04 defterindeki birleşik modellerle aynı biçim).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.sft_egit import eksik_dosyalari_kopyala, model_yukle  # noqa: E402


def birlestir(model: str, adaptor: str, cikti: str):
    from peft import PeftModel
    from transformers import AutoTokenizer
    taban = model_yukle(model, torch.float32)
    m = PeftModel.from_pretrained(taban, adaptor).merge_and_unload().to(torch.bfloat16)
    hedef = Path(cikti)
    hedef.mkdir(parents=True, exist_ok=True)
    m.save_pretrained(str(hedef), safe_serialization=True)
    AutoTokenizer.from_pretrained(model).save_pretrained(str(hedef))
    eksik_dosyalari_kopyala(model, hedef)
    print(f"[birlestir] {adaptor} → {cikti}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adaptor", required=True)
    ap.add_argument("--cikti", required=True)
    a = ap.parse_args()
    birlestir(a.model, a.adaptor, a.cikti)
