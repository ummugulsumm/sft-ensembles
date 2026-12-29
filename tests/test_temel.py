"""Ağ gerektirmeyen temel testler: python -m pytest tests -q  (ya da python tests/test_temel.py)"""
import json
import random
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import bolme, istem, puanlama, veri  # noqa: E402


def _tal_ornek(qid, konu, harf="C", problem=None):
    return {
        "queId": qid, "difficulty": "2", "qtype": "single_choice",
        "problem": problem or f"What is {qid} plus one? Question number {qid}.",
        "answer_option_list": [[{"aoVal": h, "content": f"${i}$"}] for i, h in enumerate("ABCDE")],
        "knowledge_point_routes": [f"Overseas Competition->Knowledge Point->{konu}->Alt"],
        "answer_analysis": [f"Add one to {qid}."], "answer_value": harf,
    }


def test_tal_adaptoru_ve_dogrulama():
    with tempfile.TemporaryDirectory() as d:
        yol = Path(d) / "train.json"
        yol.write_text(json.dumps([_tal_ornek("q1", "Number Theory Modules")]), encoding="utf-8")
        k = list(veri.tal_scq5k(yol, "train"))[0]
        assert k["secenekler"]["C"] == "$2$" and k["cevap"] == "C"
        assert k["konu_yolu"][2] == "Number Theory Modules"
        assert veri.dogrula(k) == []
        assert veri.dogrula({**k, "cevap": "F"})


def test_kutulu_cevap():
    assert veri.kutulu_cevap(r"so \boxed{\frac{1}{2}} done") == r"\frac{1}{2}"
    assert veri.kutulu_cevap("none") is None


def test_cevap_cikarma():
    cs = "coktan_secmeli"
    assert puanlama.cevap_cikar("adım adım...\nCevap: C", cs) == "C"
    assert puanlama.cevap_cikar("so...\nAnswer: (B)", cs) == "B"
    assert puanlama.cevap_cikar(r"Answer: $\textbf{(D)}$", cs) == "D"
    assert puanlama.cevap_cikar(r"thus \boxed{E}", cs) == "E"
    assert puanlama.cevap_cikar("Answer: Alice wins", cs) is None
    assert puanlama.cevap_cikar("", cs) is None
    s = "sayisal"
    assert puanlama.cevap_cikar(r"... \boxed{\dfrac{3}{4}}", s) == r"\dfrac{3}{4}"
    k = {"cevap_turu": s, "cevap": r"\frac{3}{4}"}
    assert puanlama.dogru_mu("0.75", k) and puanlama.dogru_mu(r"\dfrac{3}{4}", k)
    assert puanlama.dogru_mu("1,000", {"cevap_turu": s, "cevap": "1000"})
    assert not puanlama.dogru_mu("0.7", k)


def test_istatistik():
    lo, hi = puanlama.wilson(50, 100)
    assert 0.40 < lo < 0.41 and 0.59 < hi < 0.60
    assert puanlama.mcnemar_kesin(0, 0) == 1.0
    assert puanlama.mcnemar_kesin(0, 10) < 0.01


def test_istem_ve_hedef():
    k = {"dil": "tr", "soru": "2+2 kaçtır?", "secenekler": {"A": "3", "B": "4"}, "cevap": "B", "cozum": "2+2=4."}
    assert istem.duz_istem(k).endswith("Çözüm:")
    assert istem.hedef(k).endswith("Cevap: B")
    assert "Şıklar" in istem.sohbet_istem(k)[0]["content"]


def test_bolme_kurallari_ve_sizinti():
    rng = random.Random(0)
    konular = ["Number Theory Modules", "Geometry Modules", "Calculation Modules", "Tiny Module"]
    agirlik = [400, 300, 300, 10]
    with tempfile.TemporaryDirectory() as d:
        tr, te = [], []
        n = 0
        for konu, w in zip(konular, agirlik):
            for _ in range(w):
                n += 1
                tr.append(_tal_ornek(f"t{n}", konu, problem=f"Unique train problem {n} about {konu} {rng.random()}"))
            for _ in range(w // 2):
                n += 1
                te.append(_tal_ornek(f"s{n}", konu, problem=f"Unique test problem {n} {rng.random()}"))
        # Bilerek sızıntı: bir test sorusunun aynısı eğitimde
        tr.append(_tal_ornek("leak", konular[0], problem=te[0]["problem"]))
        (Path(d) / "tr.json").write_text(json.dumps(tr), encoding="utf-8")
        (Path(d) / "te.json").write_text(json.dumps(te), encoding="utf-8")
        kayit = list(veri.tal_scq5k(Path(d) / "tr.json", "train")) + list(veri.tal_scq5k(Path(d) / "te.json", "test"))
        # (a) Resmî test korunur, tekilleme kapalı: sızıntı güvenlik ağıyla eğitimden atılır
        s = bolme.bol([dict(k) for k in kayit], 2, 50, 0.15, 0.2, tohum=0,
                      resmi_testi_kullan=True, tekille=False, digeri_at=False)
        r = s["rapor"]
        assert r["elenen"]["egitim_test_yakin_kopya"] >= 1
        assert all(k["id"] != "tal_en_train_leak" for k in s["train"])
        assert bolme.DIGER in r["konu_x_bolme"]          # küçük konu birleşti
        assert bolme.kurallari_denetle(r) and "EĞİTİM" in bolme.kurallari_denetle(r)[0]

        # (b) Varsayılan: havuzla, önce tekille, Diger'i at
        s = bolme.bol([dict(k) for k in kayit], 2, 50, 0.15, 0.2, tohum=0)
        r = s["rapor"]
        assert r["elenen"]["yakin_kopya_tekilleme"] == 1  # sızan ikiz tek kayda indi
        assert r["elenen"]["egitim_test_yakin_kopya"] == 0
        assert r["elenen"]["kucuk_konu_diger"] == 10 + 5
        assert bolme.DIGER not in r["konu_x_bolme"]
        ids = [k["id"] for k in s["train"]] + [k["id"] for k in s["dev"]] + [k["id"] for k in s["test"]]
        assert len(ids) == len(set(ids))                 # bölmeler ayrık
        for konu, v in r["konu_x_bolme"].items():        # katmanlı: her konu test'te de var
            assert v.get("test", 0) > 0 and v.get("train", 0) > 0, konu
        boy = {k: len(v) for k, v in s["uzman"]["konu"].items()}
        assert sorted(boy.values()) == sorted(len(v) for v in s["uzman"]["rastgele"].values())

        # Belirlenimlilik: aynı girdi + tohum → aynı parmak izi (Drive'sız çalışmanın dayanağı)
        from src import hazirla
        s2 = bolme.bol([dict(k) for k in kayit], 2, 50, 0.15, 0.2, tohum=0)
        assert hazirla.bolme_parmak_izi(s) == hazirla.bolme_parmak_izi(s2)
        s3 = bolme.bol([dict(k) for k in kayit], 2, 50, 0.15, 0.2, tohum=1)
        assert hazirla.bolme_parmak_izi(s) != hazirla.bolme_parmak_izi(s3)


def test_kopya_taramasi_hiz_ve_dogruluk():
    import time
    rng = random.Random(3)
    kelimeler = "apple pencil train number sum product prime digit square cube remainder ratio".split()
    kayit = [{"id": f"q{i}", "soru": " ".join(rng.choice(kelimeler) for _ in range(30)) + f" {i}"} for i in range(3000)]
    kayit.append({"id": "kopya", "soru": kayit[5]["soru"]})
    t = time.time()
    tekil, kumeler = bolme.kopyalari_tekille([dict(k) for k in kayit], esik=0.8)
    assert ["kopya", "q5"] in [sorted(c) for c in kumeler] and len(tekil) == len(kayit) - 1
    assert time.time() - t < 60


def test_ogretmen_secimi():
    from src import ogretmen
    k = {"id": "x", "dil": "en", "soru": "2+2?", "secenekler": {"A": "3", "B": "4"}, "cevap": "B",
         "cevap_turu": "coktan_secmeli", "cozum": "human: 2+2=4", "konu": "Calc"}
    ciktilar = ["2 plus 2 makes 4, a long winded explanation.\nAnswer: B",
                "2+2=4 so the result is four.\nAnswer: B",
                "Answer: B",                                  # çözüm yok → elenir
                "2+2=3\nAnswer: A",                           # yanlış
                "<think>hmm let me think about it"]           # düşünme kesildi
    a = ogretmen.adaylari_degerlendir(k, ciktilar)
    assert [x["dogru"] for x in a] == [True, True, False, False, False]
    r = ogretmen.cozum_kaydi(k, a, None)
    assert r["cozum"] == "2+2=4 so the result is four." and r["asama"] == 1 and r["dogru_orani"] == 0.4
    a2 = ogretmen.adaylari_degerlendir(k, ["<think>reasoning...</think>Since 2+2=4, pick B.\n**Answer:** B"])
    r2 = ogretmen.cozum_kaydi(k, ogretmen.adaylari_degerlendir(k, ["Answer: A"]), a2)
    assert r2["asama"] == 2 and r2["cozum"] == "Since 2+2=4, pick B."
    r3 = ogretmen.cozum_kaydi(k, ogretmen.adaylari_degerlendir(k, ["Answer: A"]), [])
    assert r3["cozum_kaynagi"] == "insan"
    sft, rap = ogretmen.sft_kumesi([k, {**k, "id": "y", "cozum": None}],
                                   [r, {"id": "y", "cozum": None, "cozum_kaynagi": None}])
    assert len(sft) == 1 and rap["Calc"] == {"ogretmen": 1, "dustu": 1}


def test_yer_tutucu_cozum_ve_bos_soru():
    assert veri.gercek_cozum("N/A．") is None and veri.gercek_cozum("N/A. Revise from x") is None
    assert veri.gercek_cozum("47+53=100") == "47+53=100"
    assert veri.soru_bos_mu("~\\uline{~~~~~}~") and not veri.soru_bos_mu("$$6+2=$$")


def test_secenek_icerigi_eslesmesi():
    sec = {"A": "$$4002$$", "B": "$$2001$$", "C": "$$672$$ kg", "D": "$\\dfrac{3}{4}$", "E": "None of the above"}
    cs = "coktan_secmeli"
    assert puanlama.cevap_cikar(r"so $$\\boxed{4002}$$", cs, sec) == "A"
    assert puanlama.cevap_cikar(r"Answer: 672", cs, sec) == "C"
    assert puanlama.cevap_cikar(r"\\boxed{0.75}", cs, sec) == "D"
    assert puanlama.cevap_cikar(r"\\boxed{999}", cs, sec) is None
    assert puanlama.cevap_cikar(r"\\boxed{4002}", cs, None) is None          # seçenek verilmezse eski davranış
    assert puanlama.cevap_cikar("Answer: B", cs, sec) == "B"                  # harf her zaman önce
    iki = {"A": "$$5$$", "B": "$$5.0$$"}
    assert puanlama.cevap_cikar(r"\\boxed{5}", cs, iki) == "A"                # tam eşleşme sayısal eşleşmeden önce


def test_ogretmen_duzeltmeleri():
    from src import ogretmen
    k = {"id": "x", "dil": "en", "soru": "33 boxes in 3 days, 18 per day in 4 days; daily average?",
         "secenekler": {"A": "$$12$$", "B": "$$14$$", "C": "$$15$$", "D": "$$None$$"}, "cevap": "C",
         "cevap_turu": "coktan_secmeli", "cozum": None, "konu": "W"}
    # 1) Düşünme açıkken </think> yoksa kesilmiştir (şablon <think>'i istemde tutar)
    kesik = "The user wants me to solve... 18*4=72 ... Answer: C"
    assert ogretmen.adaylari_degerlendir(k, [kesik], dusunme_acik=True)[0]["dogru"] is False
    assert ogretmen.adaylari_degerlendir(k, [kesik], dusunme_acik=False)[0]["dogru"] is True
    # 2) Sondaki dolgu satırları atılır, ortadakiler kalır
    g = ogretmen.cozum_govdesi("1. Check the given options to see which is even:\n   A) 12 yes\n2. 18*4=72\n"
                               "3. Compare the result with the given options.\n4. Select option C.\nAnswer: C")
    assert g.endswith("2. 18*4=72") and g.startswith("1. Check the given options")
    # 3) Değeri içeren (hesap yapan) çözüm, daha kısa 'plan' çözüme tercih edilir
    plan = "1. Multiply 18 by 4.\n2. Add 33.\n3. Divide by 7.\nAnswer: C"
    hesap = "1. 18 x 4 = 72.\n2. 72 + 33 = 105.\n3. 105 / 7 = 15.\nAnswer: C"
    a = ogretmen.adaylari_degerlendir(k, [plan, hesap])
    assert [x["deger"] for x in a] == [False, True]
    assert ogretmen.sec(a)["govde"].endswith("= 15.")
    # 4) Değer kontrolü yapılamayan şıkta (metin) karar verilemez → None, en kısa kuralı geçerli
    k2 = {**k, "cevap": "D"}
    assert ogretmen.adaylari_degerlendir(k2, [plan.replace("C", "D")])[0]["deger"] is None
    # 5) Ham çıktılardan yeniden seçim
    r = ogretmen.ham_ciktilardan_cozumler([k], {"x": [plan, hesap]}, {"x": [kesik]})
    assert r[0]["asama"] == 1 and r[0]["deger_iceriyor"] is True


def test_yardimci_dosya_kopyalama_dizin_dosyasini_atlar():
    import tempfile
    from src import sft_egit
    with tempfile.TemporaryDirectory() as d:
        kaynak, hedef = Path(d) / "k", Path(d) / "h"
        kaynak.mkdir(); hedef.mkdir()
        for ad in ("model.safetensors.index.json", "model.safetensors-00001-of-00001.safetensors",
                   "preprocessor_config.json", "chat_template.jinja", "config.json"):
            (kaynak / ad).write_text("x")
        (hedef / "config.json").write_text("bizim")
        sft_egit.eksik_dosyalari_kopyala(str(kaynak), hedef)
        assert sorted(p.name for p in hedef.iterdir()) == ["chat_template.jinja", "config.json", "preprocessor_config.json"]
        assert (hedef / "config.json").read_text() == "bizim"


def test_topluluk_analizi():
    from src import topluluk
    def m(satirlar):
        return {"satirlar": [{"id": i, "konu": k, "tahmin": t, "dogru": t == c} for i, k, t, c in satirlar]}
    A, B = "Calculation Modules", "Counting Modules"
    # sorular: 1(A, doğru A), 2(B, doğru B), 3(B, doğru C)
    s = {"tum_t0": m([(1, A, "A", "A"), (2, B, "B", "B"), (3, B, "A", "C")]),
         "base_3ornek": m([(1, A, "B", "A"), (2, B, "B", "B"), (3, B, None, "C")]),
         "uzman_calculation_t0": m([(1, A, "A", "A"), (2, B, "B", "B"), (3, B, None, "C")]),
         "uzman_counting_t0": m([(1, A, "D", "A"), (2, B, "A", "B"), (3, B, "C", "C")])}
    r = topluluk.analiz(s, "tum_t0")
    assert r["yonlendirilmis"]["dogru"] == 2          # 1 ve 3
    assert r["cogunluk"]["dogru"] == 3                # 1,2: eşitlikte calculation; 3: cevapsız oy vermez
    assert r["en_az_biri"] == 1.0
    assert abs(r["konu_disi_ort"] - 1 / 3) < 1e-9     # yalnız 2. soruyu konu dışı uzman bildi


def test_opd_tam_kl():
    """Tam ters-KL gradyanı = örneklem kaybı gradyanının (tüm token'lar üzerinden) beklenen değeri; öğretmen = öğrenci → 0."""
    try:
        import torch
        from src import opd
    except ImportError:
        print("  (torch/peft yok, atlandı)")
        return
    torch.manual_seed(0)
    bas = torch.nn.Linear(6, 11, bias=False).double()
    ho = torch.randn(5, 6, dtype=torch.double, requires_grad=True)
    ht = torch.randn(5, 6, dtype=torch.double)
    kl = opd.tam_ters_kl(bas, ho, ht, parca=2)
    g_tam, = torch.autograd.grad(kl.sum(), ho)
    lo, lt = torch.log_softmax(bas(ho).float(), -1), torch.log_softmax(bas(ht).float(), -1)
    beklenen = -(lo.detach().exp() * (lt - lo).detach() * lo).sum()   # E_x~p[ −avantaj(x)·log p(x) ]
    g_bek, = torch.autograd.grad(beklenen, ho)
    assert torch.allclose(g_tam, g_bek, atol=1e-5), (g_tam - g_bek).abs().max()
    assert (kl > 0).all() and opd.tam_ters_kl(bas, ht, ht).abs().max() < 1e-6


def test_opd_satir_hizalama():
    import torch
    from src import opd
    ids, att, hed = opd.satir_hizala([[5, 6, 7, 8], [5, 6, 9]], [2, 1], pad_id=0, cihaz=torch.device("cpu"))
    assert ids.tolist() == [[5, 6, 7, 8], [5, 6, 9, 0]]
    assert att.tolist() == [[1, 1, 1, 1], [1, 1, 1, 0]]
    assert hed.tolist() == [[False, False, True, True], [False, True, True, False]]
    # hedef[:, 1:] → tahmin edilen token konumları: satır 0'da 7, 8; satır 1'de 6, 9
    assert ids[:, 1:][hed[:, 1:]].tolist() == [7, 8, 6, 9]


if __name__ == "__main__":
    for ad, f in list(globals().items()):
        if ad.startswith("test_"):
            f()
            print("OK", ad)
