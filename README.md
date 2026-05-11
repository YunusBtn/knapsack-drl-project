# Knapsack Probleminin Çözümünde Derin Pekiştirmeli Öğrenme

Bu klasör, Algoritma ve Analizi dersi için hazırlanmış uçtan uca çalıştırılabilir bir 0/1 Knapsack + Deep Reinforcement Learning projesidir. Proje; kaynak kodları, deney sonuçlarını, eğitilmiş modeli, LaTeX kaynaklarını, IEEE tarzı akademik bildiri şablonunu ve LaTeX'ten üretilmiş final PDF raporunu içerir.

## Proje yapısı

```text
knapsack_drl_project/
├── main.py                         # Deneyi çalıştırmak için kısa giriş noktası
├── experiments/
│   └── run_experiments.py          # Eğitim, test, tablo ve grafik üretimi
├── src/
│   ├── environment.py              # 0/1 Knapsack pekiştirmeli öğrenme ortamı
│   ├── baselines.py                # Greedy ve dinamik programlama taban yöntemleri
│   └── dqn_agent.py                # Deep Q-Network ajanı
├── latex/
│   ├── main.tex                    # Akademik bildiri ana dosyası
│   ├── main.pdf                    # LaTeX çıktısı
│   ├── IEEEtran.cls                # IEEE tarzı paper şablonu
│   ├── IEEEtran.bst                # IEEE kaynakça stili
│   ├── references.bib              # Kaynakça dosyası
│   ├── figures/                    # Deney grafiklerinin PDF çıktıları
│   ├── tables/                     # LaTeX tabloları
│   └── template/                   # Şablon açıklaması
├── models/
│   └── dqn_knapsack.pt             # Eğitilmiş DQN model ağırlıkları
├── results/
│   ├── metrics.csv                 # Test metrikleri
│   ├── training_log.csv            # Eğitim günlüğü
│   └── summary.json                # Deney özeti
├── requirements.txt
├── Makefile
└── paper.pdf                       # Hazır final bildiri PDF'i
```

## Kurulum

Python 3.10+ önerilir.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

## Deneyi yeniden üretme

```bash
python main.py --episodes 500 --test-size 300 --validation-size 100
```

Bu komut şu dosyaları yeniden üretir:

- `results/metrics.csv`
- `results/training_log.csv`
- `results/summary.json`
- `models/dqn_knapsack.pt`
- `latex/figures/*.pdf`
- `latex/tables/*.tex`

## LaTeX PDF derleme

Yerel derleme:

```bash
cd latex
latexmk -pdf -interaction=nonstopmode main.tex
cp main.pdf ../paper.pdf
```

Overleaf kullanacaksanız `latex/` klasörünün tamamını yükleyin. Sadece `main.tex` veya sadece `main.pdf` yüklemeyin; `IEEEtran.cls`, `IEEEtran.bst`, `references.bib`, `figures/` ve `tables/` dosya/klasörleri de gereklidir.

## Sonuç özeti

500 eğitim bölümü ve her test dağılımı için 300 görülmemiş örnekle elde edilen sonuçlarda DQN, greedy-tuzak veri setinde optimumun yaklaşık 0.992'sine ulaşmış ve greedy yöntemini örneklerin yaklaşık yüzde 94'ünde geçmiştir. Rastgele ve korelasyonlu veri setlerinde ise greedy yöntem daha yüksek ortalama oran üretmiştir. Bu nedenle raporda sonuç, "DQN belirli dağılımlarda greedy'yi geçebilir, ancak genel amaçlı optimum garantisi vermez" şeklinde yorumlanmıştır.

## Kişiselleştirme

Teslim etmeden önce `latex/main.tex` içindeki `Öğrenci Adı Soyadı` ve `Öğrenci No: 000000000` alanlarını kendi bilgilerinizle değiştirin. GitHub bağlantısını eklemek isterseniz giriş veya deneysel kurulum bölümüne kısa bir dipnot ekleyebilirsiniz.
