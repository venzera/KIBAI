# Обязательная литература / Required reading

## 01. Предсказание Tm белка — классическое ML

1. **Jarzab et al. (2020). [Meltome atlas—thermal proteome stability across the tree of life](https://doi.org/10.1038/s41592-020-0801-4).** *Nature Methods.* — Масштабное экспериментальное исследование термостабильности 48 тысяч белков из 13 организмов.
2. **Yang et al. (2019). [ProTstab – predictor for cellular protein stability](https://doi.org/10.1186/s12864-019-6138-7).** *BMC Genomics.* — Применение градиентного бустинга и признаков аминокислотной последовательности для предсказания Tm.
3. Berezovsky et al. (2005). [Entropic Stabilization of Proteins and Its Proteomic Consequences](https://pmc.ncbi.nlm.nih.gov/articles/PMC1239905/). *PLoS Computational Biology.* — Биофизическое обоснование связи аминокислотного состава, отношения Arg/Lys и термостабильности.
4. Li & Godzik (2006). [CD-HIT: a fast program for clustering and comparing large sets of protein or nucleotide sequences](https://doi.org/10.1093/bioinformatics/btl158). *Bioinformatics.* — Кластеризация гомологичных последовательностей.
5. **Joeres et al. (2025). [Data splitting to avoid information leakage with DataSAIL](https://doi.org/10.1038/s41467-025-58606-8).** *Nature Communications.* — Утечка данных и корректное разделение биологических объектов на обучающую и тестовую выборки.

## 02. Pima Diabetes — классификация табличных данных

1. **Smith et al. (1988). [Using the ADAP Learning Algorithm to Forecast the Onset of Diabetes Mellitus](https://pmc.ncbi.nlm.nih.gov/articles/PMC2245318/).** — Оригинальная работа по предсказанию диабета на данных популяции Pima с применением ранней нейронной сети.
2. Perez-Lebel et al. (2022). [Benchmarking missing-values approaches for predictive models on health databases](https://doi.org/10.1093/gigascience/giac013). *GigaScience.* — Сравнение методов обработки пропущенных значений на медицинских данных.
3. **Grinsztajn et al. (2022). [Why do tree-based models still outperform deep learning on tabular data?](https://arxiv.org/abs/2207.08815).** *NeurIPS.* — Почему классическое ML зачастую превосходит нейронные сети на табличных данных.
4. Wilson et al. (2017). [The Marginal Value of Adaptive Gradient Methods in Machine Learning](https://arxiv.org/abs/1705.08292). *NeurIPS.* — Сравнение SGD и адаптивных оптимизаторов с точки зрения обобщающей способности.
5. Keskar et al. (2017). [On Large-Batch Training for Deep Learning: Generalization Gap and Sharp Minima](https://arxiv.org/abs/1609.04836). *ICLR.* — Исследование влияния размера батча на обобщающую способность нейронных сетей.

## 03. MAX–ДНК — предсказание ΔΔG связывания

1. **Maerkl & Quake (2007). [A systems approach to measuring the binding energy landscapes of transcription factors](https://doi.org/10.1126/science.1131007).** *Science.* — Оригинальная работа по MITOMI и экспериментальному измерению энергетического ландшафта связывания транскрипционных факторов с ДНК.
2. Stormo (2013). [Modeling the specificity of protein-DNA interactions](https://pmc.ncbi.nlm.nih.gov/articles/PMC4101922/). *Quantitative Biology.* — Теоретические основы PWM, энергетических матриц и моделирования специфичности связывания.
3. **Mathelier & Wasserman (2013). [The Next Generation of Transcription Factor Binding Site Prediction](https://doi.org/10.1371/journal.pcbi.1003214).** *PLoS Computational Biology.* — Моделирование межпозиционных зависимостей в ДНК-мотивах, включая анализ экспериментальных энергий связывания MAX.
4. Alipanahi et al. (2015). [Predicting the sequence specificities of DNA- and RNA-binding proteins by deep learning](https://pubmed.ncbi.nlm.nih.gov/26213851/). *Nature Biotechnology.* — DeepBind, одна из основополагающих работ по применению CNN к регуляторным последовательностям.
5. Quang & Xie (2016). [DanQ: a hybrid convolutional and recurrent deep neural network for quantifying the function of DNA sequences](https://pmc.ncbi.nlm.nih.gov/articles/PMC4914104/). *Nucleic Acids Research.* — Совместное применение CNN и рекуррентных сетей для анализа функциональных свойств ДНК.

## Практический ML — PyTorch

1. **Glorot & Bengio (2010). [Understanding the difficulty of training deep feedforward neural networks](https://proceedings.mlr.press/v9/glorot10a.html).** *AISTATS.* — Роль инициализации весов, функций активации и распространения градиентов при обучении MLP.
2. **Kingma & Ba (2015). [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980).** *ICLR.* — Оригинальная статья об оптимизаторе Adam.
3. Smith (2017). [Cyclical Learning Rates for Training Neural Networks](https://arxiv.org/abs/1506.01186). *WACV.* — Выбор learning rate и его влияние на процесс обучения нейронных сетей.
4. Fawcett (2006). [An introduction to ROC analysis](https://doi.org/10.1016/j.patrec.2005.10.010). *Pattern Recognition Letters.* — Интерпретация ROC-кривых, выбор порогов классификации и оценка качества моделей.
5. **Whalen et al. (2022). [Navigating the pitfalls of applying machine learning in genomics](https://doi.org/10.1038/s41576-021-00434-9).** *Nature Reviews Genetics.* — Типичные ошибки при применении ML к биологическим данным, валидация, предобработка и воспроизводимость результатов.

## 04. Белковые языковые модели — FluorCode

1. **Sou & Ziajowska (2026). [FluorCode: Predicting Fluorescent Protein Photophysical Properties with LoRA-Fine-Tuned Protein Language Models](https://openreview.net/pdf/398c7ba5ab7becaffb55aa1847167d2837c1eff2.pdf).** *ICML AI for Science Workshop.* — Предсказание спектральных характеристик флуоресцентных белков, chromophore-aware pooling и разделение выборок с использованием MMseqs2.
2. Lambert (2019). [FPbase: a community-editable fluorescent protein database](https://doi.org/10.1038/s41592-019-0352-8). *Nature Methods.* — База экспериментально определённых свойств флуоресцентных белков.
3. Tam & Zhang (2022). [FPredX: Interpretable models for the prediction of spectral maxima, brightness, and oligomeric states of fluorescent proteins](https://doi.org/10.1002/prot.26270). *Proteins.* — Предсказание спектральных характеристик посредством one-hot encoding и градиентного бустинга.
4. **Rives et al. (2021). [Biological structure and function emerge from scaling unsupervised learning to 250 million protein sequences](https://pmc.ncbi.nlm.nih.gov/articles/PMC8053943/).** *PNAS.* — Фундаментальная работа по ESM и извлечению биологической информации из эмбеддингов белковых последовательностей.
5. Elnaggar et al. (2023). [Ankh: Optimized Protein Language Model Unlocks General-Purpose Modelling](https://arxiv.org/abs/2301.06568). *Препринт.* — Разработка эффективной белковой языковой модели, оптимизация архитектуры и стратегии предобучения.

## 05. Автоэнкодеры — анализ single-cell RNA-seq

1. Zheng et al. (2017). [Massively parallel digital transcriptional profiling of single cells](https://doi.org/10.1038/ncomms14049). *Nature Communications.* — Экспериментальная технология высокопроизводительного scRNA-seq и анализ популяций PBMC (исследование более крупного набора PBMC, не непосредственно PBMC3k).
2. **Lopez et al. (2018). [Deep generative modeling for single-cell transcriptomics](https://doi.org/10.1038/s41592-018-0229-2).** *Nature Methods.* — scVI, применение вариационных автоэнкодеров для моделирования экспрессии генов.
3. **Eraslan et al. (2019). [Single-cell RNA-seq denoising using a deep count autoencoder](https://doi.org/10.1038/s41467-018-07931-2).** *Nature Communications.* — Устранение технического шума в данных scRNA-seq с помощью автоэнкодеров.
4. Balın et al. (2019). [Concrete Autoencoders: Differentiable Feature Selection and Reconstruction](https://proceedings.mlr.press/v97/balin19a.html). *ICML.* — Дифференцируемый отбор признаков, в том числе выбор информативных генов для восстановления профиля экспрессии.
5. Heydari et al. (2022). [ACTIVA: realistic single-cell RNA-seq generation with automatic cell-type identification using introspective variational autoencoders](https://doi.org/10.1093/bioinformatics/btac095). *Bioinformatics.* — Генерация синтетических профилей экспрессии с учётом клеточного типа и аугментация редких клеточных популяций.

## 06. CNN — классификация хромосом

1. **Hu et al. (2019). [Classification of Metaphase Chromosomes Using Deep Convolutional Neural Network](https://doi.org/10.1089/cmb.2018.0212).** *Journal of Computational Biology.* — Оригинальная статья авторов датасета [Chromosome-Images](https://github.com/Xi-Hu/Chromosome-Images), используемого на практикуме.
2. He et al. (2016). [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385). *CVPR.* — Оригинальная работа по архитектуре ResNet и остаточным связям.
3. Shorten & Khoshgoftaar (2019). [A survey on Image Data Augmentation for Deep Learning](https://doi.org/10.1186/s40537-019-0197-0). *Journal of Big Data.* — Методы аугментации изображений и борьбы с переобучением CNN.
4. **Selvaraju et al. (2017). [Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization](https://arxiv.org/abs/1610.02391).** *ICCV.* — Визуализация областей изображения, влияющих на предсказание CNN.
5. **Yagis et al. (2021). [Effect of data leakage in brain MRI classification using 2D convolutional neural networks](https://doi.org/10.1038/s41598-021-01681-w).** *Scientific Reports.* — Демонстрация последствий некорректного разделения медицинских изображений на обучающие и тестовые выборки.
