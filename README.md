# SFT Ensembles: konu uzmanlarından tek modele

YTÜ Kolektif Öğrenme 2026/1 dönem projesi. Aynı SFT veri kümesinden üç tür model elde edilip karşılaştırılır:

1. Konulara göre ayrılmış alt kümelerle eğitilen **uzman modeller**
2. Verinin tamamıyla eğitilen **tek model**
3. Uzmanların **on-policy distillation (OPD)** ile tek modelde birleştirilmesi

Temel model Qwen3.5-0.8B-Base, veri [TAL-SCQ5K](https://huggingface.co/datasets/math-eval/TAL-SCQ5K) (İngilizce bölüm, MIT). Veri bu depoda yoktur; defterler Hugging Face'ten indirir ve aynı bölmeyi tohumla yeniden üretir (parmak izi `76e50818fcc2`).

## Sonuçlar (tek tohum, doğruluk %)

| Model | Dev (486) | Test (809) |
|---|---|---|
| Base, 3 örnek (referans) | 39,1 | 37,9 |
| Uzmanlar (5 model, aralık) | 52,7 – 55,8 | 49,9 – 53,9 |
| Yönlendirilmiş uzmanlar (soru → kendi konusunun uzmanı) | 56,0 | 55,3 |
| Uzmanların çoğunluk oyu | – | 63,5 |
| Tüm-veri modelinin 5 örneğinin çoğunluk oyu | – | 66,4 |
| Uzmanların birleşimi (LoRA ortalaması) | – | 55,0 |
| OPD-1: birleşimden başlayan (63 adım, T4) | – | 53,0 |
| OPD-2: eğitimsiz modelden başlayan (84 adım, T4) | – | 57,1 |
| Tüm veri SFT | 59,1 | 57,4 |

Ayrıntılar: `sonuclar/`.

## Çalıştırma (Google Colab, GPU)

Defterler numara sırasıyla çalışır; ilk hücreden sonra oturum yeniden başlatılır.

| Defter | İş |
|---|---|
| `01_veri_inceleme_ve_bolme` | Veri inceleme, tekilleştirme, konuya göre katmanlı bölme (CPU yeter) |
| `02_baslangic_olcumu` | Temel modellerin dev ölçümü |
| `03_ogretmen_cozumleri` | Qwen3.5-4B ile çözüm üretimi, cevap anahtarıyla doğrulama |
| `04_sft_egitimi` | Tüm veri + 5 uzman için LoRA SFT ve dev ölçümü |
| `05_opd` | Çok öğretmenli OPD |
| `06_test_birlesim_opd` | Test ölçümü, uzman birleştirme, OPD (T4 dahil her GPU) |
| `07_oylama_kontrolu_opd2` | Oylama kontrolü, sıfırdan başlayan OPD, isteğe bağlı dış referans |

## Kod

| Dosya | İçerik |
|---|---|
| `src/veri.py` | Ortak veri biçimi ve adaptörler |
| `src/bolme.py` | Konu ataması, yakın kopya taraması, katmanlı bölme |
| `src/hazirla.py` | Veriyi indirip aynı bölmeyi yeniden üretme, parmak izi |
| `src/istem.py` | İstem ve hedef şablonları |
| `src/ogretmen.py` | Öğretmen çözümlerinin ayıklanması ve seçimi |
| `src/sft_egit.py` | LoRA ile SFT (parçalı kayıp) |
| `src/birlestir.py` | Adaptörü temel modele birleştirme |
| `src/opd.py` | Uzman birleştirme ve çok öğretmenli OPD |
| `src/degerlendir.py`, `src/puanlama.py`, `src/ozet.py` | Üretim, puanlama, Wilson GA, McNemar, özet tablo |
| `src/topluluk.py` | Yönlendirilmiş uzmanlar ve çoğunluk oyu |

Testler ağ ve GPU gerektirmez: `python tests/test_temel.py`
