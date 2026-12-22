# KIBAI — семинары по ИИ в биологии, КИБ НГУ

Репозиторий семинаров: [github.com/venzera/KIBAI](https://github.com/venzera/KIBAI)

Материалы 2026 года разложены по занятиям. В каждой папке есть `README.md` с кратким описанием, аннотацией и списком литературы. Общий список собран в [`Required_reading.md`](Required_reading.md). Блокноты прошлых лет лежат в папке [`прошлые года`](прошлые%20года).

## 2026

| Папка | Занятие | Данные |
|---|---|---|
| [`01_tm_classical_ml`](01_tm_classical_ml) | Предсказание Tm белка, классическое ML | `tm.csv` лежит рядом с блокнотом |
| [`02_pima_diabetes`](02_pima_diabetes) | Pima Diabetes | блокнот скачивает `diabetes.csv` |
| [`03_max_ddg`](03_max_ddg) | MAX–ДНК, предсказание ΔΔG | блокнот скачивает `MAX_summary_ddGs.xls` и `1HLO.pdb` |
| [`Практический ML`](Практический%20ML) | Основы PyTorch и классификатор рака лёгкого | `cancer.csv` лежит рядом с блокнотом |
| [`04_plm_fluorcode`](04_plm_fluorcode) | Белковые языковые модели, FluorCode | таблицы рядом с блокнотом; позиции хромофора читаются с GitHub FluorCode |
| [`05_vae_autoencoders`](05_vae_autoencoders) | AE / DAE / VAE на PBMC3k | блокнот берёт локальный `pbmc3k_ae.csv` или скачивает его |
| [`06_chromo_cnn`](06_chromo_cnn) | CNN классификация хромосом | блокнот клонирует [Chromosome-Images](https://github.com/Xi-Hu/Chromosome-Images) |

## Как запускать

1. Склонируйте репозиторий.
2. Откройте папку нужного занятия.
3. Запускайте блокнот сверху вниз. Если данные скачиваются в первой ячейке, интернет нужен один раз.

Colab-ссылки этого года:

- Diabetes: https://colab.research.google.com/drive/1cTE8BGMFBslFwYNNmRzxLpQ5JTL2Xu17
- ΔΔG: https://colab.research.google.com/drive/1BTGUiCg5eX-cz3uhHQpeVcLiKh6X9ZOn
- FluorCode: https://www.kaggle.com/code/venzelele/plmseminar
- VAE: https://colab.research.google.com/drive/1-Ew8tUERlE77r4tweg3tIqcdfuvLATXr

## Прошлые годы

Старые семинары, архивы и таблицы собраны в [`прошлые года`](прошлые%20года): `seminar1.py`, `seminar2.py`, `seminar3.ipynb`, `seminar7_10.ipynb`, `seminar_biopython.ipynb`, `seminar_lung_cancer.ipynb`, `Protein_ligand.ipynb`.
