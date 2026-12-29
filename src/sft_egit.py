"""LoRA ile SFT (tüm veri / konu uzmanı / rastgele bölme uzmanı).

Ayrı bir süreçte çalıştırılır (GPU belleği her koşudan sonra tamamen boşalsın diye):
    python -m src.sft_egit --model Qwen/Qwen3.5-0.8B-Base --veri sft.jsonl --cikti modeller/tum \
        [--bolme-dosyasi uzman_bolmeleri.json --bolme konu/Calculation Modules] --tohum 0

Çıktılar (--cikti altında):
    adaptor/    LoRA ağırlıkları (bf16) — OPD'de öğretmen olarak kullanılır
    birlesik/   LoRA birleştirilmiş tam model — vLLM ile değerlendirme için
    egitim_kaydi.json  ayarlar, örnek sayıları, kayıp geçmişi, süre

Kayıp yalnızca hedef (çözüm + 'Answer: X' + EOS) token'larında hesaplanır.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # torch'tan ÖNCE

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.checkpoint import checkpoint  # noqa: E402
from torch.utils.data import Dataset  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import istem  # noqa: E402
from src.veri import jsonl_oku  # noqa: E402


# ---------------------------------------------------------------- model / LoRA
def model_yukle(ad: str, dtype=torch.bfloat16):
    """Modeli ÖZGÜN mimarisiyle yükler (Qwen3.5 → ...ForConditionalGeneration).
    Böylece birleştirilmiş model, vLLM'in zaten yükleyebildiği mimariyle kaydedilir."""
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText
    for sinif in (AutoModelForImageTextToText, AutoModelForCausalLM):
        try:
            try:
                return sinif.from_pretrained(ad, dtype=dtype)
            except TypeError:  # eski transformers
                return sinif.from_pretrained(ad, torch_dtype=dtype)
        except (ValueError, KeyError):
            continue
    raise RuntimeError(f"{ad} yüklenemedi")


def lora_hedefleri(model) -> list[str]:
    """Yalnız DİL modelinin doğrusal katmanları (görü kodlayıcısı ve lm_head hariç), tam adlarıyla."""
    adlar = []
    for ad, m in model.named_modules():
        if not isinstance(m, torch.nn.Linear):
            continue
        kucuk = ad.lower()
        if any(x in kucuk for x in ("visual", "vision", "lm_head", "embed", "merger", "mtp")):
            continue
        adlar.append(ad)
    if not adlar:
        raise RuntimeError("LoRA hedefi bulunamadı")
    return adlar


# ---------------------------------------------------------------- parçalı kayıp
def _ic_model(model):
    m = getattr(model, "module", model)
    return m.get_base_model() if hasattr(m, "get_base_model") else m


def _parca_kaybi(lm_head, h, y):
    return F.cross_entropy(lm_head(h).float(), y, reduction="sum")


def parcali_kayip(model, inputs: dict, parca: int = 1024) -> torch.Tensor:
    """Tam logit tablosunu (B × T × ~248k) hiç oluşturmadan çapraz entropi.

    Yalnız hedef konumlarının gizli durumları alınır; lm_head bunlara parça parça uygulanır ve her
    parça geri yayılımda yeniden hesaplanır (checkpoint) → logit belleği parça boyutuyla sınırlı.
    Değer, modelin kendi kaybıyla aynıdır (hedef token'ları üzerinden ortalama).
    """
    ic = _ic_model(model)
    gizli = ic.model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"]).last_hidden_state
    y = inputs["labels"][:, 1:]
    maske = y != -100
    h = gizli[:, :-1][maske]
    hedef = y[maske]
    toplam = gizli.new_zeros((), dtype=torch.float32)
    for i in range(0, h.shape[0], parca):
        toplam = toplam + checkpoint(_parca_kaybi, ic.lm_head, h[i:i + parca], hedef[i:i + parca], use_reentrant=False)
    return toplam / max(1, hedef.numel())


def egitici_sinifi():
    from transformers import Trainer

    class ParcaliKayipTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            kayip = parcali_kayip(model, inputs)
            return (kayip, None) if return_outputs else kayip
    return ParcaliKayipTrainer


# ---------------------------------------------------------------- veri
class SFTVeri(Dataset):
    def __init__(self, kayitlar: list[dict], tok, maks_uzunluk: int):
        self.ornekler, self.atlanan = [], 0
        eos = tok.eos_token or ""
        for k in kayitlar:
            p = tok(istem.duz_istem(k), add_special_tokens=False).input_ids
            h = tok(istem.hedef(k) + eos, add_special_tokens=False).input_ids
            if len(p) + len(h) > maks_uzunluk:
                self.atlanan += 1
                continue
            self.ornekler.append({"input_ids": p + h, "labels": [-100] * len(p) + h})

    def __len__(self):
        return len(self.ornekler)

    def __getitem__(self, i):
        return self.ornekler[i]


def harmanla(pad_id: int):
    def f(grup):
        n = max(len(g["input_ids"]) for g in grup)
        ids = torch.full((len(grup), n), pad_id, dtype=torch.long)
        lab = torch.full((len(grup), n), -100, dtype=torch.long)
        att = torch.zeros((len(grup), n), dtype=torch.long)
        for i, g in enumerate(grup):
            L = len(g["input_ids"])
            ids[i, :L] = torch.tensor(g["input_ids"])
            lab[i, :L] = torch.tensor(g["labels"])
            att[i, :L] = 1
        return {"input_ids": ids, "labels": lab, "attention_mask": att}
    return f


def kayitlari_sec(veri: str, bolme_dosyasi: str | None, bolme: str | None) -> list[dict]:
    kayitlar = jsonl_oku(veri)
    if not bolme:
        return kayitlar
    tur, ad = bolme.split("/", 1)
    ids = set(json.loads(Path(bolme_dosyasi).read_text(encoding="utf-8"))[tur][ad])
    return [k for k in kayitlar if k["id"] in ids]


def eksik_dosyalari_kopyala(kaynak_model: str, hedef: Path):
    """İşlemci/şablon dosyaları (preprocessor_config, chat_template...) birleşik modelde de olsun."""
    try:
        if os.path.isdir(kaynak_model):
            kok = Path(kaynak_model)
        else:
            from huggingface_hub import snapshot_download
            kok = Path(snapshot_download(kaynak_model, allow_patterns=["*.json", "*.jinja", "*.txt", "*.model"]))
        for f in kok.iterdir():
            # Ağırlık dosyaları ve ağırlık DİZİNLERİ (model.safetensors.index.json) kopyalanmaz:
            # dizin, orijinal modelin parça adlarını gösterir ve vLLM'i olmayan dosyayı aramaya iter.
            if (f.is_file() and ".safetensors" not in f.name and not f.name.endswith(".index.json")
                    and not (hedef / f.name).exists()):
                shutil.copy(f, hedef / f.name)
    except Exception as e:  # pragma: no cover
        print("UYARI: yardımcı dosyalar kopyalanamadı:", e)


# ---------------------------------------------------------------- ana
def egit(a) -> dict:
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer, TrainingArguments

    t0 = time.time()
    torch.manual_seed(a.tohum)
    cikti = Path(a.cikti)
    cikti.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.model)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    kayitlar = kayitlari_sec(a.veri, a.bolme_dosyasi, a.bolme)
    ds = SFTVeri(kayitlar, tok, a.maks_uzunluk)
    print(f"[sft] {a.bolme or 'tum'}: {len(ds)} örnek (uzunluk nedeniyle atlanan {ds.atlanan})", flush=True)

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = model_yukle(a.model, dtype)
    hedefler = lora_hedefleri(model)
    model = get_peft_model(model, LoraConfig(r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=a.lora_dropout,
                                             target_modules=hedefler, bias="none"))
    model.print_trainable_parameters()

    etkin_batch = a.batch * a.birikim
    adim = max(1, -(-len(ds) // etkin_batch)) * a.epok
    arg = TrainingArguments(
        output_dir=str(cikti / "_gecici"), per_device_train_batch_size=a.batch,
        gradient_accumulation_steps=a.birikim, num_train_epochs=a.epok, learning_rate=a.lr,
        lr_scheduler_type="cosine", warmup_steps=max(1, int(0.05 * adim)), weight_decay=0.0,
        logging_steps=max(1, adim // 40), save_strategy="no", report_to=[], seed=a.tohum, data_seed=a.tohum,
        bf16=dtype == torch.bfloat16, remove_unused_columns=False, dataloader_num_workers=0,
        gradient_checkpointing=a.grad_checkpoint, max_steps=a.maks_adim if a.maks_adim else -1)
    egitici = egitici_sinifi()(model=model, args=arg, train_dataset=ds, data_collator=harmanla(pad_id))
    sonuc = egitici.train()

    # LoRA ağırlıklarını bf16 kaydet (boyut yarıya iner)
    for ad, p in model.named_parameters():
        if "lora_" in ad:
            p.data = p.data.to(torch.bfloat16)
    model.save_pretrained(str(cikti / "adaptor"))
    tok.save_pretrained(str(cikti / "adaptor"))
    if not a.birlestirme:
        birlesik = model.merge_and_unload()
        birlesik.save_pretrained(str(cikti / "birlesik"), safe_serialization=True)
        tok.save_pretrained(str(cikti / "birlesik"))
        eksik_dosyalari_kopyala(a.model, cikti / "birlesik")
    shutil.rmtree(cikti / "_gecici", ignore_errors=True)

    kayit = {"model": a.model, "bolme": a.bolme or "tum", "ornek": len(ds), "atlanan": ds.atlanan,
             "adim": egitici.state.global_step, "egitim_kaybi": sonuc.training_loss,
             "kayip_gecmisi": [x for x in egitici.state.log_history if "loss" in x],
             "ayarlar": {k: v for k, v in vars(a).items()}, "lora_hedef_sayisi": len(hedefler),
             "sure_dk": round((time.time() - t0) / 60, 2)}
    (cikti / "egitim_kaydi.json").write_text(json.dumps(kayit, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[sft] bitti: kayıp {sonuc.training_loss:.4f}, {kayit['sure_dk']} dk", flush=True)
    return kayit


def arguman_ayristirici():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--veri", required=True, help="SFT kayıtları (çözümleri seçilmiş train)")
    ap.add_argument("--cikti", required=True)
    ap.add_argument("--bolme-dosyasi", default=None)
    ap.add_argument("--bolme", default=None, help="'konu/<ad>' ya da 'rastgele/<ad>'; boşsa tüm veri")
    ap.add_argument("--tohum", type=int, default=0)
    ap.add_argument("--epok", type=float, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--birikim", type=int, default=4)
    ap.add_argument("--maks-uzunluk", type=int, default=1024)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--birlestirme", action="store_true", help="birleşik modeli kaydetme (yalnız adaptör)")
    ap.add_argument("--maks-adim", type=int, default=0, help="yalnız deneme için")
    return ap


if __name__ == "__main__":
    egit(arguman_ayristirici().parse_args())
