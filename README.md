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


# Полезные репозитории по ML/DL в биологии 

Подборка полезных GitHub-репозиториев: учебные материалы, курсы, ноутбуки, awesome-листы и open-source ресурсы.  
Всё можно свободно добавлять ссылками в свой репозиторий.

## Учебные курсы и ноутбуки (самые полезные для студентов)

- [kochgroup/intro_pharma_ai](https://github.com/kochgroup/intro_pharma_ai)  
  Jupyter-ноутбуки специально для студентов life sciences (химия/фарма). С нуля: Python → нейросети → GNN. Отлично работает в Google Colab.

- [deep-learning-for-biology/notebooks](https://github.com/deep-learning-for-biology/notebooks)  
  Исполняемые ноутбуки к книге *Deep Learning for Biology* (O’Reilly, 2025). Главы про белки, ДНК, графы, медицинские изображения.

- [deepchem/DeepLearningLifeSciences](https://github.com/deepchem/DeepLearningLifeSciences)  
  Код и примеры из классической книги *Deep Learning for the Life Sciences*.

- [sib-swiss/pytorch-practical-training](https://github.com/sib-swiss/pytorch-practical-training)  
  Практический crash-course по PyTorch на реальных биологических задачах (белки, single-cell, X-ray и т.д.).

- [DieStok/Basic-Machine-Learning-for-Bioinformatics](https://github.com/DieStok/Basic-Machine-Learning-for-Bioinformatics)  
  Материалы курса Utrecht University: от линейной регрессии до CNN и Keras.

- [bjornwallner/ML_medbioinfo](https://github.com/bjornwallner/ML_medbioinfo)  
  Machine Learning in Medical Bioinformatics — упражнения + подготовка.

- [ne1s0n/coding_excercises](https://github.com/ne1s0n/coding_excercises)  
  Материалы курса Physalia «Introduction to deep learning for biologists» (слайды + ноутбуки).

- [liyu95/Deep_learning_examples](https://github.com/liyu95/Deep_learning_examples)  
  8 готовых примеров DL в биоинформатике (последовательности, структура, изображения, графы).

- [ML-Bioinfo-CEITEC/ECCB2022](https://github.com/ML-Bioinfo-CEITEC/ECCB2022)  
  Туториал ECCB: от CNN до Transformers на биологических последовательностях (Colab-ноутбуки).

- [danon6868/BI-ml-course](https://github.com/danon6868/BI-ml-course)  
  Курс «Машинное обучение» для биоинформатиков (Институт биоинформатики) — на русском.

## Awesome-листы и курируемые ресурсы

- [dlopezyse/AI-for-Bio](https://github.com/dlopezyse/AI-for-Bio)  
  Отличный хаб: ноутбуки, курсы, книги, LLM в биологии, датасеты.

- [virtualramblas/awesome-deep-learning-4-life-sciences](https://github.com/virtualramblas/awesome-deep-learning-4-life-sciences)  
  Большая коллекция ресурсов по DL в life sciences / biotech / pharma.

- [DatomicsGroup/deepbio](https://github.com/DatomicsGroup/deepbio)  
  Туториалы, проекты, библиотеки, статьи и книги по DL в биомедицине.

- [HongxinXiang/awesome-ai-bioinformatics](https://github.com/HongxinXiang/awesome-ai-bioinformatics)  
  Курируемый список AI + Bioinformatics (молекулы, белки, гены).

- [XinmingTu/Awesome-Bio-ML-PKU](https://github.com/XinmingTu/Awesome-Bio-ML-PKU)  
  Ресурсы по ML + биология (курсы, репозитории, статьи).

- [hussius/deeplearning-biology](https://github.com/hussius/deeplearning-biology)  
  Список реализаций deep learning методов в биологии.

- [MachineLearningLifeScience/awesome-protein-foundation-models](https://github.com/MachineLearningLifeScience/awesome-protein-foundation-models)  
  Protein language models и foundation models.

## Библиотеки и практические инструменты (с хорошими туториалами)

- [deepchem/deepchem](https://github.com/deepchem/deepchem)  
  Одна из самых важных библиотек. Есть отличные туториалы (можно запускать в Colab).

- [FunctionLab/selene](https://github.com/FunctionLab/selene)  
  PyTorch-библиотека для deep learning на последовательностях.

## Open / Free учебники и книги (из GitHub)

- [zaneveld/full_spectrum_bioinformatics](https://github.com/zaneveld/full_spectrum_bioinformatics)  
  **Full Spectrum Bioinformatics** — бесплатный интерактивный учебник по биоинформатике на Python (Jupyter). Есть раздел по Machine Learning.

- [MichelNivard/biobook](https://github.com/MichelNivard/biobook)  
  Черновик книги про Language Models / Deep Learning в геномике (можно читать онлайн).

- [docxology/biology_textbook](https://github.com/docxology/biology_textbook)  
  Open-source вводный учебник по биологии (CC BY 4.0). Не про ML, но полезен как база.

- [AstraZeneca/biology-for-ai](https://github.com/AstraZeneca/biology-for-ai)  
  Силлабус «Biology for AI people» + рекомендации книг и праймеров.

---

**Рекомендация**:
1. Начать с `kochgroup/intro_pharma_ai` или `deepchem` туториалов.
2. Потом взять `deep-learning-for-biology/notebooks` или `sib-swiss/pytorch-practical-training`.
3. Держать открытыми awesome-листы (`AI-for-Bio`, `awesome-deep-learning-4-life-sciences`).

