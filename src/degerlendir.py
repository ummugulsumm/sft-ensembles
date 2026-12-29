"""vLLM ile değerlendirme (ayrı süreçte çalıştırılır; her model yeni bir süreçte yüklenir).

    python -m src.degerlendir --model modeller/tum/birlesik --veri bolme/dev.jsonl \
        --cikti-dizin sonuclar/EXP-004 --ad tum_t0
    python -m src.degerlendir --model Qwen/Qwen3.5-0.8B-Base --veri bolme/dev.jsonl \
        --cikti-dizin sonuclar/EXP-004 --ad base_3ornek --ornek 3 --ornek-havuzu bolme/train.jsonl

Test kümesi yalnızca --test-onayi ile değerlendirilir (protokol: test en sonda, bir kez).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import istem, puanlama  # noqa: E402
from src.veri import jsonl_oku, jsonl_yaz  # noqa: E402


def istemleri_kur(kayitlar: list[dict], sablon: str, ornek: int, havuz: list[dict] | None, tohum: int):
    if sablon == "sohbet":
        return [istem.sohbet_istem(k) for k in kayitlar]
    ornekler = random.Random(tohum).sample([k for k in (havuz or []) if k.get("cozum")], ornek) if ornek else []
    return [istem.az_atisli_istem(k, ornekler) for k in kayitlar]


def hf_uret(model_yolu: str, istemler, sablon: str, maks: int, dtype: str, batch: int, dil: str):
    """vLLM'in çalışmadığı/uygun olmadığı GPU'lar için (ör. T4) HF generate ile açgözlü üretim.
    Döner: [(metin, token_sayisi, bitis)] — vLLM çıktısıyla aynı alanlar."""
    import torch
    from transformers import AutoTokenizer
    from src.sft_egit import model_yukle
    tok = AutoTokenizer.from_pretrained(model_yolu)
    tok.padding_side = "left"
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    m = model_yukle(model_yolu, getattr(torch, dtype)).to(cihaz).eval()
    if sablon == "sohbet":
        metinler = [tok.apply_chat_template(x, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                    for x in istemler]
    else:
        metinler = list(istemler)
    durdur = istem.durdurma_dizileri(dil)
    sira = sorted(range(len(metinler)), key=lambda i: len(metinler[i]))
    sonuc = [None] * len(metinler)
    for b in range(0, len(sira), batch):
        parca = sira[b:b + batch]
        enc = tok([metinler[i] for i in parca], return_tensors="pt", padding=True, add_special_tokens=False).to(cihaz)
        with torch.no_grad():
            g = m.generate(**enc, do_sample=False, max_new_tokens=maks, pad_token_id=pad,
                           eos_token_id=tok.eos_token_id, stop_strings=durdur, tokenizer=tok)
        for j, i in enumerate(parca):
            ids = g[j, enc["input_ids"].shape[1]:].tolist()
            bitis = "length"
            if tok.eos_token_id in ids:
                ids = ids[:ids.index(tok.eos_token_id)]
                bitis = "stop"
            ids = [t for t in ids if t != pad]
            metin = tok.decode(ids, skip_special_tokens=True)
            for d in durdur:
                if d in metin:
                    metin = metin[:metin.index(d)]
                    bitis = "stop"
            sonuc[i] = (metin, len(ids), bitis)
        print(f"[deg-hf] {min(b + batch, len(sira))}/{len(sira)}", flush=True)
    return sonuc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--veri", required=True)
    ap.add_argument("--cikti-dizin", required=True)
    ap.add_argument("--ad", required=True)
    ap.add_argument("--sablon", choices=["duz", "sohbet"], default="duz")
    ap.add_argument("--ornek", type=int, default=0)
    ap.add_argument("--ornek-havuzu", default=None)
    ap.add_argument("--maks-token", type=int, default=1024)
    ap.add_argument("--tohum", type=int, default=0)
    ap.add_argument("--test-onayi", action="store_true")
    ap.add_argument("--motor", choices=["vllm", "hf"], default="vllm")
    ap.add_argument("--dtype", default="bfloat16", help="vllm: bfloat16/float16/float32; hf: float32 önerilir (T4)")
    ap.add_argument("--hf-batch", type=int, default=64)
    ap.add_argument("--ornekleme", type=int, default=0, help="N>0: soru başına N çözüm örnekle (yalnız vllm); "
                                                             "<ad>_s1..sN olarak ayrı ayrı puanlanır (oylama kontrolü)")
    ap.add_argument("--sicaklik", type=float, default=0.7, help="yalnız --ornekleme ile")
    ap.add_argument("--metin-modeli", action="store_true", help="görsel bileşeni olmayan model (ör. Bilge-9B-base)")
    ap.add_argument("--bellek", type=float, default=0.85)
    a = ap.parse_args()

    if "test" in Path(a.veri).name and not a.test_onayi:
        raise SystemExit("Test kümesi --test-onayi olmadan değerlendirilemez (protokol).")
    veri = jsonl_oku(a.veri)
    havuz = jsonl_oku(a.ornek_havuzu) if a.ornek_havuzu else None
    istemler = istemleri_kur(veri, a.sablon, a.ornek, havuz, a.tohum)
    t = time.time()
    if a.motor == "hf" and a.ornekleme:
        raise SystemExit("--ornekleme yalnız vllm motoruyla")
    if a.motor == "hf":
        uret = hf_uret(a.model, istemler, a.sablon, a.maks_token, a.dtype, a.hf_batch, veri[0].get("dil", "en"))
        tah = [{"id": k["id"], "cikti": c, "token": n, "bitis": b} for k, (c, n, b) in zip(veri, uret)]
    else:
        os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
        from vllm import LLM, SamplingParams
        ek = {} if a.metin_modeli else {"limit_mm_per_prompt": {"image": 0, "video": 0}}
        llm = LLM(model=a.model, dtype=a.dtype, max_model_len=8192, gpu_memory_utilization=a.bellek,
                  max_num_seqs=256, seed=a.tohum, **ek)
        n_ornek = max(1, a.ornekleme)
        sp = SamplingParams(n=n_ornek, temperature=a.sicaklik if a.ornekleme else 0.0, max_tokens=a.maks_token,
                            stop=istem.durdurma_dizileri(veri[0].get("dil", "en")), seed=a.tohum)
        if a.sablon == "sohbet":
            out = llm.chat(istemler, sp, chat_template_kwargs={"enable_thinking": False})
        else:
            out = llm.generate(istemler, sp)
        tahler = [[{"id": k["id"], "cikti": o.outputs[j].text, "token": len(o.outputs[j].token_ids),
                    "bitis": o.outputs[j].finish_reason} for k, o in zip(veri, out)] for j in range(n_ornek)]
    sure = time.time() - t
    if a.motor == "hf":
        kaydet_ve_yazdir(a, veri, tah, a.ad, sure)
    elif not a.ornekleme:
        kaydet_ve_yazdir(a, veri, tahler[0], a.ad, sure)
    else:
        for j, tah in enumerate(tahler, 1):
            kaydet_ve_yazdir(a, veri, tah, f"{a.ad}_s{j}", sure)


def kaydet_ve_yazdir(a, veri, tah, ad, sure):
    d = Path(a.cikti_dizin)
    d.mkdir(parents=True, exist_ok=True)
    jsonl_yaz(tah, d / f"{ad}.jsonl")
    p = puanlama.puanla(veri, tah)
    p["ozet"].update({"sure_sn": round(sure, 1), "model": a.model, "veri": a.veri, "sablon": a.sablon,
                      "motor": a.motor, "dtype": a.dtype,
                      "ornek": a.ornek, "sicaklik": a.sicaklik if a.ornekleme else 0.0, "kesilen": sum(x["bitis"] == "length" for x in tah),
                      "ort_token": round(sum(x["token"] for x in tah) / max(1, len(tah)), 1)})
    (d / f"{ad}_puan.json").write_text(json.dumps(p, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[deg] {ad}: {p['ozet']['dogruluk']:.4f} ({p['ozet']['dogru']}/{p['ozet']['n']}) "
          f"cevapsız {p['ozet']['cevapsiz']} kesilen {p['ozet']['kesilen']}", flush=True)
    for kk, v in p["konu"].items():
        print(f"      {str(kk):40s} n={v['n']:4d}  {v['dogruluk']:.3f}", flush=True)


if __name__ == "__main__":
    main()
