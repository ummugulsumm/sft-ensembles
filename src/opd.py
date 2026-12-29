"""Çok öğretmenli on-policy distillation (MOPD) — konu uzmanlarından tek öğrenciye.

Kurulum (tek GPU, tek temel model):
  * Temel model bir kez yüklenir; her konu uzmanı ayrı bir LoRA adaptörü olarak eklenir (donuk).
  * Öğrenci de bir LoRA adaptörüdür ("ogrenci"). Başlangıç: uzman adaptörlerinin birleşimi
    (PEFT combination_type="cat" → ΔW_öğrenci = ortalama ΔW_uzman, tam eşitlik; rank = Σr).
  * Her adımda öğrenci, train sorularına KENDİ çözümünü üretir (örnekleme, T=1).
  * Her çözüm, sorunun konusundaki uzman tarafından token token puanlanır.
  * Kayıp (Thinking Machines OPD tarifi): örneklenen her token için
        avantaj_t = log p_öğretmen(x_t) − log p_öğrenci(x_t)      (sabit, gradyan yok)
        kayıp     = − Σ_t avantaj_t · log p_öğrenci(x_t) / token sayısı
    Bu, ters-KL'nin (öğrenci ‖ öğretmen) örneklenen token üzerinden politika-gradyanı tahminidir.
  * --kayip tam: aynı amacın gürültüsüz hali. Her konumda ters-KL tüm sözlük üzerinden hesaplanır
        KL_t = Σ_v p_öğrenci(v) · [log p_öğrenci(v) − log p_öğretmen(v)]
    Örneklem kaybının gradyanı, bu gradyanın tek token'lık (yüksek varyanslı) tahminidir.
  * --baslangic sifir: öğrenci eğitimsiz temel modelden (B=0, boş LoRA) başlar; bütün kazanç OPD'den gelir.

Kullanım:
    python -m src.opd --model Qwen/Qwen3.5-0.8B-Base --uzman-haritasi uzmanlar.json \
        --veri sft.jsonl --cikti modeller/opd_t0 [--sadece-birlesim] [--adim 3 --batch 8]
uzmanlar.json: {"Calculation Modules": "/yol/uzman_calculation_t0/adaptor", ...}
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch  # noqa: E402
from torch.utils.checkpoint import checkpoint  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import istem, puanlama  # noqa: E402
from src.sft_egit import _ic_model, eksik_dosyalari_kopyala, model_yukle  # noqa: E402
from src.veri import jsonl_oku  # noqa: E402

OGRENCI = "ogrenci"


# ---------------------------------------------------------------- log-olasılık
def _parca_logp(lm_head, h, y):
    lg = lm_head(h).float()
    return lg.gather(1, y[:, None]).squeeze(1) - torch.logsumexp(lg, dim=-1)


def token_logp(model, input_ids, attention_mask, hedef, parca: int = 128, egitim: bool = True):
    """hedef[b, j] = True olan konumlardaki token'ların log-olasılığı (düz vektör, satır sırasıyla).
    Tam logit tablosu kurulmaz; lm_head parça parça uygulanır (eğitimde checkpoint ile)."""
    ic = _ic_model(model)
    gizli = ic.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state
    maske = hedef[:, 1:]
    h = gizli[:, :-1][maske]
    y = input_ids[:, 1:][maske]
    cikti = []
    for i in range(0, h.shape[0], parca):
        if egitim:
            cikti.append(checkpoint(_parca_logp, ic.lm_head, h[i:i + parca], y[i:i + parca], use_reentrant=False))
        else:
            cikti.append(_parca_logp(ic.lm_head, h[i:i + parca], y[i:i + parca]))
    return torch.cat(cikti) if cikti else h.new_zeros(0, dtype=torch.float32)


def _parca_kl(lm_head, h_o, h_t):
    lo = torch.log_softmax(lm_head(h_o).float(), dim=-1)
    lt = torch.log_softmax(lm_head(h_t).float(), dim=-1)
    return (lo.exp() * (lo - lt)).sum(-1)


def gizli_sec(model, input_ids, attention_mask, hedef):
    """hedef token'ları TAHMİN EDEN konumların son katman gizli durumları (düz, satır sırasıyla)."""
    g = _ic_model(model).model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state
    return g[:, :-1][hedef[:, 1:]]


def tam_ters_kl(lm_head, h_o, h_t, parca: int = 64):
    """Konum başına tam ters-KL(öğrenci ‖ öğretmen); lm_head ortak (LoRA'sız) olduğu için gizli durumlardan hesaplanır."""
    return torch.cat([checkpoint(_parca_kl, lm_head, h_o[i:i + parca], h_t[i:i + parca], use_reentrant=False)
                      for i in range(0, h_o.shape[0], parca)])


def satir_hizala(diziler: list[list[int]], hedef_baslangic: list[int], pad_id: int, cihaz):
    """Sağdan dolgulu batch + hedef (tamamlama) maskesi."""
    n = max(len(d) for d in diziler)
    ids = torch.full((len(diziler), n), pad_id, dtype=torch.long)
    att = torch.zeros((len(diziler), n), dtype=torch.long)
    hed = torch.zeros((len(diziler), n), dtype=torch.bool)
    for i, (d, b) in enumerate(zip(diziler, hedef_baslangic)):
        ids[i, :len(d)] = torch.tensor(d)
        att[i, :len(d)] = 1
        hed[i, b:len(d)] = True
    return ids.to(cihaz), att.to(cihaz), hed.to(cihaz)


# ---------------------------------------------------------------- model kurulumu
def dtype_sec(ad: str, cihaz) -> torch.dtype:
    """auto: bf16 destekleyen GPU'da (Ampere+) bfloat16, T4 gibi eski GPU'da ve CPU'da float32."""
    if ad != "auto":
        return getattr(torch, ad)
    if cihaz.type == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8:
        return torch.bfloat16
    return torch.float32

def kur(a, cihaz):
    from peft import PeftModel
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = "left"
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    dtype = dtype_sec(a.dtype, cihaz)
    taban = model_yukle(a.model, dtype).to(cihaz)

    harita = json.loads(Path(a.uzman_haritasi).read_text(encoding="utf-8"))
    adlar = {konu: f"uzman{i}" for i, konu in enumerate(sorted(harita))}
    ilk = True
    for konu in sorted(harita):
        if ilk:
            m = PeftModel.from_pretrained(taban, harita[konu], adapter_name=adlar[konu], is_trainable=False)
            ilk = False
        else:
            m.load_adapter(harita[konu], adapter_name=adlar[konu], is_trainable=False)
    if a.baslangic == "birlesim":
        k = len(adlar)
        m.add_weighted_adapter(list(adlar.values()), [1.0 / k] * k, adapter_name=OGRENCI, combination_type="cat")
    elif a.baslangic == "sifir":  # boş LoRA: öğrenci = eğitimsiz temel model
        cfg = copy.deepcopy(m.peft_config[adlar[sorted(harita)[0]]])
        cfg.r, cfg.lora_alpha, cfg.inference_mode = a.ogrenci_r, 2 * a.ogrenci_r, False
        m.add_adapter(OGRENCI, cfg)
    else:  # hazır bir adaptörden başla (ör. tüm-veri modeli; C1 kontrolü)
        m.load_adapter(a.baslangic_adaptor, adapter_name=OGRENCI, is_trainable=True)
    m.set_adapter(OGRENCI)
    for ad, p in m.named_parameters():
        if f".{OGRENCI}." in ad:
            p.data = p.data.float()
    m.eval()  # dropout kapalı: örnekleme politikası = eğitilen politika
    return m, tok, pad_id, adlar, harita


def ogrenci_parametreleri(m):
    return [p for ad, p in m.named_parameters() if f".{OGRENCI}." in ad]


def birlesik_kaydet(m, tok, a, hedef: Path):
    """Öğrenciyi tabana birleştirip vLLM'in yükleyebileceği tam modeli kaydeder."""
    for ad in list(m.peft_config):
        if ad != OGRENCI:
            m.delete_adapter(ad)
    m.set_adapter(OGRENCI)
    birlesik = m.merge_and_unload().to(torch.bfloat16)   # diskte her zaman bf16 (boyut / tutarlılık)
    birlesik.save_pretrained(str(hedef), safe_serialization=True)
    tok.padding_side = "right"
    tok.save_pretrained(str(hedef))
    eksik_dosyalari_kopyala(a.model, hedef)


# ---------------------------------------------------------------- ana döngü
def egit(a) -> dict:
    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    random.seed(a.tohum)
    torch.manual_seed(a.tohum)
    cikti = Path(a.cikti)
    cikti.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    m, tok, pad_id, adlar, harita = kur(a, cihaz)
    print(f"[opd] uzmanlar: {adlar} | öğrenci başlangıcı: {a.baslangic}", flush=True)

    if a.sadece_birlesim:
        birlesik_kaydet(m, tok, a, cikti / "birlesik")
        print("[opd] yalnız birleşim kaydedildi", flush=True)
        return {"sadece_birlesim": True}

    kayitlar = [k for k in jsonl_oku(a.veri) if k.get("konu") in harita]
    sira = list(range(len(kayitlar)))
    random.Random(a.tohum).shuffle(sira)
    adim_sayisi = a.adim or math.ceil(len(kayitlar) * a.epok / a.batch)
    params = ogrenci_parametreleri(m)
    opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.999), weight_decay=0.0)
    print(f"[opd] {len(kayitlar)} soru, {adim_sayisi} adım × {a.batch} soru; eğitilen parametre "
          f"{sum(p.numel() for p in params) / 1e6:.1f}M", flush=True)

    gunluk = open(cikti / "opd_gunluk.jsonl", "w", encoding="utf-8")
    imlec = atlanan = 0
    for adim in range(1, adim_sayisi + 1):
        ta = time.time()
        grup = []
        for _ in range(a.batch):
            if imlec >= len(sira):
                random.Random(a.tohum + adim).shuffle(sira)
                imlec = 0
            grup.append(kayitlar[sira[imlec]])
            imlec += 1

        # 1) Öğrenci kendi çözümlerini üretir
        m.set_adapter(OGRENCI)
        istemler = [istem.duz_istem(k) for k in grup]
        enc = tok(istemler, return_tensors="pt", padding=True, add_special_tokens=False).to(cihaz)
        with torch.no_grad():
            uret = m.generate(**enc, do_sample=True, temperature=a.sicaklik, top_p=1.0, top_k=0,
                              max_new_tokens=a.maks_yeni, pad_token_id=pad_id, eos_token_id=tok.eos_token_id)
        uret = uret[:, enc["input_ids"].shape[1]:].tolist()
        diziler, baslangic, kesik, metinler = [], [], 0, []
        for i, k in enumerate(grup):
            istem_ids = enc["input_ids"][i][enc["attention_mask"][i].bool()].tolist()
            tam = uret[i]
            if tok.eos_token_id in tam:
                tam = tam[:tam.index(tok.eos_token_id) + 1]
            else:
                tam = [t for t in tam if t != pad_id]
                kesik += 1
            if not tam:
                tam = [tok.eos_token_id]
            diziler.append(istem_ids + tam)
            baslangic.append(len(istem_ids))
            metinler.append(tok.decode(tam, skip_special_tokens=True))
        del enc
        torch.cuda.empty_cache()
        sure_uretim = time.time() - ta

        # 2) Öğretmen log-olasılıkları (konuya göre adaptör), 3) öğrenci gradyanı
        toplam_token = sum(len(d) - b for d, b in zip(diziler, baslangic))
        opt.zero_grad(set_to_none=True)
        rkl_toplam, konu_rkl = 0.0, defaultdict(list)
        try:
            for s in range(0, len(grup), a.mikro):
                dil = slice(s, s + a.mikro)
                ids, att, hed = satir_hizala(diziler[dil], baslangic[dil], pad_id, cihaz)
                satir_konu = [k["konu"] for k in grup[dil]]
                uzunluk = hed[:, 1:].sum(1).tolist()
                # öğretmen: satırları konuya göre grupla
                ogretmen = [None] * len(satir_konu)
                with torch.no_grad():
                    for konu in sorted(set(satir_konu)):
                        sec = [i for i, x in enumerate(satir_konu) if x == konu]
                        m.set_adapter(adlar[konu])
                        if a.kayip == "tam":
                            c = gizli_sec(m, ids[sec], att[sec], hed[sec])
                        else:
                            c = token_logp(m, ids[sec], att[sec], hed[sec], egitim=False)
                        for i, parca in zip(sec, torch.split(c, [uzunluk[j] for j in sec])):
                            ogretmen[i] = parca
                m.set_adapter(OGRENCI)  # öğrenci adaptörünü yeniden eğitilebilir yapar, uzmanları dondurur
                if a.kayip == "tam":
                    kl = tam_ters_kl(_ic_model(m).lm_head, gizli_sec(m, ids, att, hed), torch.cat(ogretmen))
                    kayip = kl.sum() / max(1, toplam_token)
                    rkl = kl.detach()
                else:
                    lp_o = token_logp(m, ids, att, hed, egitim=True)
                    lp_t = torch.cat(ogretmen)
                    avantaj = (lp_t - lp_o.detach())
                    kayip = -(avantaj * lp_o).sum() / max(1, toplam_token)
                    rkl = (lp_o.detach() - lp_t)
                kayip.backward()
                rkl_toplam += rkl.sum().item()
                for i, parca in enumerate(torch.split(rkl, uzunluk)):
                    konu_rkl[satir_konu[i]].append(parca.mean().item())
        except torch.OutOfMemoryError:
            opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            print(f"[opd] adım {adim}: bellek yetmedi, bu adım atlandı", flush=True)
            atlanan += 1
            if atlanan > 5:
                raise
            continue
        olcek = min(1.0, adim / max(1, a.isinma))
        for g in opt.param_groups:
            g["lr"] = a.lr * olcek
        gn = torch.nn.utils.clip_grad_norm_(params, a.grad_kirp).item()
        opt.step()

        dogru = sum(puanlama.dogru_mu(puanlama.cevap_cikar(t, k["cevap_turu"], k.get("secenekler")), k)
                    for t, k in zip(metinler, grup))
        satir = {"adim": adim, "ters_kl": rkl_toplam / max(1, toplam_token),
                 "konu_ters_kl": {k: sum(v) / len(v) for k, v in konu_rkl.items()},
                 "uretim_dogruluk": dogru / len(grup), "ort_uzunluk": toplam_token / len(grup),
                 "kesik_orani": kesik / len(grup), "grad_norm": gn, "lr": a.lr * olcek,
                 "sure_uretim_sn": round(sure_uretim, 1), "sure_adim_sn": round(time.time() - ta, 1)}
        gunluk.write(json.dumps(satir, ensure_ascii=False) + "\n")
        gunluk.flush()
        dur = a.maks_dakika and (time.time() - t0) / 60 > a.maks_dakika
        if adim == 1 or adim % a.yazdir == 0 or adim == adim_sayisi or dur:
            kalan = (adim_sayisi - adim) * satir["sure_adim_sn"] / 60
            print(f"[opd] adım {adim}/{adim_sayisi}  ters-KL {satir['ters_kl']:.4f}  üretim doğruluğu "
                  f"{satir['uretim_dogruluk']:.2f}  uzunluk {satir['ort_uzunluk']:.0f}  kesik {satir['kesik_orani']:.2f}  "
                  f"{satir['sure_adim_sn']:.0f} sn/adım (üretim {satir['sure_uretim_sn']:.0f})  ~{kalan:.0f} dk kaldı",
                  flush=True)
        if a.ara_kayit and adim % a.ara_kayit == 0:   # oturum koparsa diye: elle indirilebilir küçük zip
            m.save_pretrained(str(cikti / "ara"), selected_adapters=[OGRENCI])
            shutil.copy(cikti / "opd_gunluk.jsonl", cikti / "ara" / "opd_gunluk.jsonl")
            shutil.make_archive(str(cikti) + "_ara", "zip", str(cikti / "ara"))
        if dur:
            print(f"[opd] süre sınırı ({a.maks_dakika} dk) doldu: {adim}. adımda duruldu", flush=True)
            adim_sayisi = adim
            break
    gunluk.close()

    m.save_pretrained(str(cikti / "adaptor"), selected_adapters=[OGRENCI])
    birlesik_kaydet(m, tok, a, cikti / "birlesik")
    kayit = {"ayarlar": vars(a), "uzmanlar": harita, "adim": adim_sayisi, "soru": len(kayitlar),
             "atlanan": atlanan, "sure_dk": round((time.time() - t0) / 60, 2)}
    (cikti / "opd_kaydi.json").write_text(json.dumps(kayit, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[opd] bitti: {kayit['sure_dk']} dk", flush=True)
    return kayit


def arguman_ayristirici():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--uzman-haritasi", required=True, help="JSON: {konu: adaptör yolu}")
    ap.add_argument("--veri", required=True, help="istem olarak kullanılacak train soruları (konu alanlı)")
    ap.add_argument("--cikti", required=True)
    ap.add_argument("--baslangic", choices=["birlesim", "sifir", "adaptor"], default="birlesim")
    ap.add_argument("--ogrenci-r", type=int, default=32, help="--baslangic sifir için LoRA rank (alfa = 2r)")
    ap.add_argument("--kayip", choices=["orneklem", "tam"], default="orneklem")
    ap.add_argument("--ara-kayit", type=int, default=0, help="N adımda bir öğrenci adaptörünü <cikti>_ara.zip olarak kaydet")
    ap.add_argument("--baslangic-adaptor", default=None)
    ap.add_argument("--sadece-birlesim", action="store_true", help="eğitmeden yalnız birleşik modeli kaydet (C2)")
    ap.add_argument("--tohum", type=int, default=0)
    ap.add_argument("--epok", type=float, default=1.0)
    ap.add_argument("--adim", type=int, default=0, help="0: epok'tan hesapla")
    ap.add_argument("--batch", type=int, default=32, help="adım başına soru (her birine 1 üretim)")
    ap.add_argument("--mikro", type=int, default=4)
    ap.add_argument("--maks-yeni", type=int, default=768)
    ap.add_argument("--sicaklik", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--isinma", type=int, default=5)
    ap.add_argument("--grad-kirp", type=float, default=1.0)
    ap.add_argument("--yazdir", type=int, default=5)
    ap.add_argument("--maks-dakika", type=float, default=0, help="0: sınırsız; dolunca durup kaydeder")
    ap.add_argument("--dtype", default="auto", choices=["auto", "float32", "float16", "bfloat16"])
    return ap


if __name__ == "__main__":
    egit(arguman_ayristirici().parse_args())
