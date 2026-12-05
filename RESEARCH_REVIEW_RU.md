# Научный обзор: continual learning, conversational memory и оптимизации Transformer

## 1. Сначала нужно разделить три разные задачи

### A. Catastrophic forgetting параметров

Это ситуация, когда при дообучении нейросети на новой задаче изменяются веса и ухудшается качество ранее изученных задач. EWC, LwF, GEM/A-GEM, Experience Replay, DER, MIR, GSS, BIR и PACL+ относятся к этому направлению.

### B. Потеря информации из диалогового контекста

LLM обычно получает ограниченное контекстное окно. Приложение должно выбирать, какие прошлые сообщения подать модели: недавние сессии, summary, retrieval или постоянные факты. Это задача memory management / retrieval / long-term conversational memory. Habr-статья, предоставленная автором, преимущественно описывает именно эту проблему и связанные способы управления контекстом.

### C. Скорость и память Transformer inference

KV cache, GQA, FlashAttention, KV-cache quantization, sparse/sliding attention и RoPE scaling меняют вычисление attention или обращение с контекстом. Они не являются сами по себе алгоритмами continual learning и не создают долговременную память пользователя.

Смешивать метрики этих трёх задач в одну таблицу нельзя.

---

## 2. Weight-level continual learning: методы и хронология

Ниже дано не универсальное числовое ранжирование (такого единого leaderboard между разными датасетами и архитектурами нет), а ориентир по механизму и опубликованным результатам. Для sensor-based HAR наиболее релевантны HAR benchmark 2021, resource-efficient replay 2022 и user-centric HAR comparison 2025.

| Год | Метод / работа | Авторы | Основная идея | Практический статус |
|---|---|---|---|---|
| 2016 | Learning without Forgetting (LwF) | Zhizhong Li, Derek Hoiem, ECCV 2016 | Сохраняет выходы старой модели через distillation на новых входах | Важный baseline без replay; качество зависит от новых входов и teacher |
| 2017 | Elastic Weight Consolidation (EWC) | James Kirkpatrick et al., PNAS 2017 | Штрафует изменение параметров, важных для прежних задач, используя приближение Fisher information | Сравнивать обязательно; не гарантирует сильный результат при большом task shift |
| 2017 | Gradient Episodic Memory (GEM) | David Lopez-Paz, Marc'Aurelio Ranzato, NeurIPS 2017 | Ограничивает градиент по нескольким constraints из episodic memory | Градиентный replay, вычислительно сложнее простого ER |
| 2019 | A-GEM | Arslan Chaudhry, Marc'Aurelio Ranzato, Marcus Rohrbach, Mohamed Elhoseiny, ICLR 2019 | Упрощает GEM: использует один reference gradient | Удобная память-градиентная baseline; не тождественна полному GEM |
| 2019 | Experience Replay (ER) | David Rolnick, Alexander Ahuja, Jonathan Schwarz, Timothy Lillicrap, Greg Wayne, NeurIPS 2019 | Сохраняет ограниченный буфер предыдущих примеров и смешивает его с новыми данными | Сильный и понятный baseline; цена — память, приватность и повторные вычисления |
| 2019 | Gradient-based Sample Selection (GSS) | Rahaf Aljundi, Min Lin, Baptiste Goujaud, Yoshua Bengio, NeurIPS 2019 | Отбирает примеры памяти по разнообразию градиентных направлений | Улучшает политику отбора replay-памяти; дополнительные вычисления |
| 2019 | Maximally Interfered Retrieval (MIR) | Rahaf Aljundi et al., NeurIPS 2019 | Выбирает из памяти примеры, на которые текущий update вероятно повлияет сильнее всего | Более адресный replay, чем случайное извлечение |
| 2020 | Dark Experience Replay (DER) | Pietro Buzzega, Matteo Boschini, Angelo Porrello, Davide Abati, Simone Calderara, NeurIPS 2020 | Хранит logits прошлых примеров и использует их в loss наряду с replay | Сильный современный replay baseline для continual classification |
| 2021 | Empirical benchmark для sensor-based HAR | Работа в Information Sciences, 2021 | Сравнивает continual learning в нескольких HAR наборах | Публикация важна для предметной области: rehearsal/replay часто обгонял regularization-подходы в их протоколах |
| 2022 | Resource-Efficient CL for Sensor-Based HAR | Clayton Souza Leite, Yu Xiao, ACM TECS 2022 | Replay с компактным представлением/выбором образцов для сенсорного HAR и ограниченного hardware | Особенно релевантен edge/HAR; оценивает память и вычисления, а не только accuracy |
| 2023/2024 | AdaER | Xingyu Li, Bo Tang, Haifeng Li; preprint 2023, Neurocomputing 2024 | Contextually-Cued Memory Recall и entropy-balanced reservoir sampling | Продвинутый механизм выборки/извлечения replay; исходная статья не доказывает лучший результат на всех HAR наборах |
| 2025 | User-centric IMU-HAR continual learning benchmark | Suguru Kanoga, Yuya Tsukiji, Ryo Karakida, Expert Systems with Applications 2025 | Сравнивает 12 continual learning методов на пяти IMU-HAR datasets в user-centric сценариях | В их протоколе ER и BIR показали сильные replay-результаты; BIR-SI/FROMP гибриды также конкурентны |
| 2025 | PACL+: Proxy-anchor and contrastive loss with Gaussian replay for sensor HAR | Dhruv Aditya Mittal, Vitor Fortes Rey, Hymalai Bello, Paul Lukowicz, Sungho Suh, Expert Systems with Applications 2025 | Proxy-Anchor + contrastive objective + Gaussian replay + knowledge distillation; оценка на WISDM, REALWORLD, MHEALTH | Один из наиболее прямо относящихся к sensor-HAR опубликованных современных кандидатов; результаты нельзя переносить без проверки на LongMemEval или иной протокол |

### Практическое ранжирование для HAR (от более слабой контрольной линии к сильным опубликованным кандидатам)

Это **не единый числовой рейтинг**, а ориентир по силе механизма и релевантным исследованиям sensor-HAR:

1. **Fine-tuning без памяти** — нижняя контрольная линия, а не метод защиты от забывания.
2. **LwF / EWC** — полезные regularization/distillation baselines; в HAR benchmark 2021 rehearsal-подходы в целом превосходили regularization на выбранных наборах [9]. Нельзя гарантировать фиксированный порядок между LwF и EWC.
3. **GEM / A-GEM** — используют episodic memory и градиентные ограничения; более прямое управление interference, но больше вычислений и памяти.
4. **Experience Replay (ER)** — сильный практический baseline: простой буфер прежних примеров. Поддержан HAR benchmark 2021 и user-centric benchmark 2025 [9, 12].
5. **DER / MIR / GSS / AdaER** — более развитые replay-варианты: сохраняют logits, отбирают конфликтующие/разнообразные примеры или адаптируют recall и sampling. Их относительный порядок зависит от датасета и бюджета памяти.
6. **BIR / BIR-SI и PACL+** — сильные современные кандидаты для отдельного sensor-HAR сравнения. User-centric IMU-HAR benchmark 2025 сообщил сильные результаты ER/BIR и конкурентоспособность BIR-SI/FROMP; PACL+ 2025 сообщил SOTA-результаты на трёх HAR benchmark datasets. Это не доказывает, что PACL+ будет лучшим на UCI HAR или LongMemEval [12, 13].

Итого: для нового weight-level HAR исследования минимальный набор должен включать Fine-tuning, EWC, LwF, A-GEM, ER, DER и по возможности PACL+ либо BIR/BIR-SI. Последние методы потребуют отдельной реализации и совпадающего экспериментального протокола.

В старом пилотном UCI HAR эксперименте автора Experience Replay действительно показал лучшие средние метрики из пяти запущенных стратегий: Average Task Accuracy 89.92%, Macro-F1 90.08%, forgetting 7.81%. Это результат конкретной линейной Softmax-модели, class-incremental порядка и пяти seeds; paired exact sign-flip p=0.0625. Он не устанавливает универсальный рейтинг методов.

### References для weight-level CL

1. Z. Li and D. Hoiem, “Learning without Forgetting,” ECCV, 2016.
2. J. Kirkpatrick et al., “Overcoming catastrophic forgetting in neural networks,” PNAS, 2017, doi:10.1073/pnas.1611835114.
3. D. Lopez-Paz and M. Ranzato, “Gradient Episodic Memory for Continual Learning,” NeurIPS, 2017.
4. A. Chaudhry et al., “Efficient Lifelong Learning with A-GEM,” ICLR, 2019.
5. D. Rolnick et al., “Experience Replay for Continual Learning,” NeurIPS, 2019.
6. R. Aljundi et al., “Gradient based sample selection for online continual learning,” NeurIPS, 2019.
7. R. Aljundi et al., “Online Continual Learning with Maximally Interfered Retrieval,” NeurIPS, 2019.
8. P. Buzzega et al., “Dark Experience for General Continual Learning: A Strong, Simple Baseline,” NeurIPS, 2020.
9. “Continual learning in sensor-based human activity recognition: An empirical benchmark analysis,” Information Sciences, 2021, doi:10.1016/j.ins.2021.04.062.
10. C. S. Leite and Y. Xiao, “Resource-Efficient Continual Learning for Sensor-Based Human Activity Recognition,” ACM TECS, 2022, doi:10.1145/3530910.
11. X. Li, B. Tang, and H. Li, “AdaER: Entropy-balanced reservoir sampling with contextually-cued memory recall for online continual learning,” Neurocomputing, 2024, doi:10.1016/j.neucom.2023.127204.
12. S. Kanoga, Y. Tsukiji, and R. Karakida, user-centric IMU-HAR continual learning benchmark, Expert Systems with Applications, 2025, doi:10.1016/j.eswa.2025.127469.
13. D. A. Mittal et al., “PACL+: Online continual learning using proxy-anchor and contrastive loss with Gaussian replay for sensor-based human activity recognition,” Expert Systems with Applications, 2025, doi:10.1016/j.eswa.2025.128603.

---

## 3. Conversational memory: what should be ranked in the new Java project

Здесь EWC/LwF/GEM не являются прямыми baseline: мы не переобучаем веса Qwen в эксперименте. Мы оцениваем, какие части истории нужно извлечь и подать в один и тот же LLM.

| Method | Implementation in project | Main failure mode |
|---|---|---|
| Recent-window / truncation | Последние диалоговые сессии в пределах бюджета | Старый факт полностью теряется, даже если он критичен |
| BM25 | Лексический поиск по истории | Плохо на перефразировании и семантических связях |
| Dense RAG | Векторный поиск с nomic-embed-text | Семантически похожий, но неправильный по времени факт может быть извлечён |
| Hierarchical summary | Суммирование старых блоков + свежие сессии verbatim | Детали и точные формулировки теряются при суммировании; есть стоимость summary generation |
| Hybrid temporal RAG | Dense + BM25 + temporal/recency + recent sessions | Чувствителен к score weights; необходимо проверять конфликты старых и новых фактов |

LongMemEval предложил задачу долгосрочной conversational memory и набор из 500 вопросов, охватывающих information extraction, multi-session reasoning, temporal reasoning, knowledge updates и abstention. Benchmark разделяет стадии indexing, retrieval и reading. Наш локальный стенд использует открытые данные LongMemEval-S, но измеряет строгий нормализованный EM, token F1 и evidence-session recall. Эти метрики не эквивалентны официальной LLM-judge процедуре LongMemEval.

### Предварительный порядок сравнения application-level memory

Для долгосрочной памяти чат-ассистента разумно проверить методы в следующем порядке по сложности, но не считать эту последовательность доказанным рейтингом качества:

1. Recent-window — самый простой baseline, ожидаемо слабый на старых фактах.
2. BM25 — лексический retrieval.
3. Dense RAG — семантический retrieval.
4. Hierarchical summary — компрессия истории; может терять точные детали.
5. Hybrid temporal RAG — объединяет несколько сигналов и является сильной исследовательской гипотезой, но может ошибаться при конфликте устаревших и новых фактов.

Фактического победителя для выбранного локального Qwen3.5 определит только полный LongMemEval-S. Это отдельное сравнение от таблицы HAR continual learning.

### References для conversational memory

14. D. Wu et al., “LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory,” ICLR, 2025. https://github.com/xiaowu0162/LongMemEval
15. L. Liu et al., “Lost in the Middle: How Language Models Use Long Contexts,” TACL, 2024.
16. “A unified view of a human digital twin,” Human-Intelligent Systems Integration, 2022, doi:10.1007/s42454-022-00041-x.
17. B. Gaffinet et al., “Human Digital Twins: A systematic literature review and concept disambiguation for industry 5.0,” Computers in Industry, 2025, doi:10.1016/j.compind.2024.104230.
18. Habr, статья, предоставленная автором, https://habr.com/ru/companies/bothub/articles/1047194/ (популярное объяснение контекстного окна, KV-cache и memory management; не первоисточник алгоритмов).

---

## 4. Transformer optimization methods: происхождение и применимость к Qwen3.5-0.8B

| Год | Метод / первичная работа | Авторы | Для чего нужен | Статус в выбранной модели / проекте |
|---|---|---|---|---|
| 2019 | RoPE, “RoFormer” (первоначальная версия — 2021 preprint, конференционная версия 2022) | Jianlin Su et al. | Кодирует относительную позицию через вращение Q/K | Qwen3.5 уже использует RoPE; scaling не включаем без необходимости |
| 2020 | Longformer / local + global sparse attention | Iz Beltagy, Matthew E. Peters, Arman Cohan | Ограничивает attention ближайшим окном и global tokens | Не переключатель в Ollama для Qwen3.5 |
| 2020 | BigBird sparse attention | Manzil Zaheer et al. | Block sparse pattern: local, random, global | Не включён как runtime-флаг в данном проекте |
| 2023 | Sliding Window Attention in Mistral 7B | Albert Q. Jiang et al. / Mistral team | Каждый слой attention работает с ограниченным окном | Не следует путать с app-level recent-window baseline |
| 2023 | GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints | Joshua Ainslie et al., EMNLP 2023 | Делит KV heads между группами query heads, уменьшает KV memory/bandwidth | Qwen3.5 gated attention уже использует GQA 8Q/2KV; повторно включать нельзя |
| 2022 | FlashAttention | Tri Dao et al., NeurIPS 2022 | IO-aware exact attention; уменьшает движение данных между HBM/SRAM | Runtime option в Ollama, если поддерживается backend |
| 2023/2024 | FlashAttention-2 | Tri Dao, ICLR 2024 | Улучшает параллелизм и утилизацию GPU | Используется только когда runtime/backend действительно предоставляет его |
| 2023 | YaRN: Efficient Context Window Extension of Large Language Models | Peng et al. | Расширение контекстного окна через адаптацию RoPE | Не требуется для первого запуска: модель заявляет 262K native context |
| 2023+ | KV-cache quantization | Несколько runtime/system implementations | Уменьшает память K/V cache (например, Q8_0 вместо F16) | В проекте сравнивается F16 vs Q8_0 вместе с FlashAttention, если поддерживается Ollama/backend |

### Что уже есть в Qwen3.5-0.8B

По model card: 0.8B parameters, 24 layers, hybrid architecture with Gated DeltaNet and Gated Attention, attention blocks use 8 query heads / 2 KV heads (GQA), RoPE dimension 64, native context 262,144 tokens, Apache 2.0 license. Это бесплатный локальный pretrained model; проект не обучает её заново.

Из этого следуют строгие правила эксперимента:

- GQA — часть checkpoint, а не отдельное изменение runtime. Для сравнения GQA нужен другой checkpoint/архитектура и контролируемое обучение или известные checkpoints.
- RoPE — уже в архитектуре. RoPE scaling не нужен в рамках native context; расширять до сверхдлинного окна без отдельной валидации нельзя.
- Qwen3.5 уже использует Gated DeltaNet в гибридной схеме; это не равнозначно включению произвольного BigBird/Longformer sparse attention.
- Sliding-window attention на уровне сети не включается данным приложением. `recent-window` — baseline приложения, который сокращает передаваемую историю.
- KV cache сохраняет вычисленные ключи/значения в пределах текущей генерации/сеанса работы backend; это временный inference cache, а не persistent memory.
- FlashAttention + Q8 KV cache — измеряемое runtime-изменение, а не новый алгоритм защиты от catastrophic forgetting.

### References для attention/runtime

19. J. Su et al., “RoFormer: Enhanced Transformer with Rotary Position Embedding,” 2021/2022.
20. I. Beltagy, M. E. Peters, and A. Cohan, “Longformer: The Long-Document Transformer,” 2020.
21. M. Zaheer et al., “Big Bird: Transformers for Longer Sequences,” NeurIPS, 2020.
22. A. Q. Jiang et al., “Mistral 7B,” 2023.
23. J. Ainslie et al., “GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints,” EMNLP, 2023.
24. T. Dao et al., “FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness,” NeurIPS, 2022.
25. T. Dao, “FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning,” ICLR, 2024.
26. J. Peng et al., “YaRN: Efficient Context Window Extension of Large Language Models,” 2023.

---

## 5. Выбор для первого контролируемого эксперимента

**LLM:** Qwen3.5-0.8B через локальный Ollama; если машина выдерживает и качество 0.8B недостаточно, повторить тест на Qwen3.5-2B как отдельный experiment/model dimension.

**Memory baselines:** recent-window, BM25, dense RAG, hierarchical summary, hybrid temporal RAG.

**Best method:** выбирается только после полного LongMemEval-S и анализа EM/F1/evidence recall с учётом latency. До результатов нельзя утверждать, что hybrid или summary лучше.

**Runtime A/B:** после выбора одной memory strategy сравнить F16 KV-cache baseline и FlashAttention + Q8 KV cache. Не менять одновременно модель, memory strategy, prompt и dataset subset.

**Научная новизна:** пока это воспроизводимый сравнительный эксперимент и инженерный прототип, а не доказанно новый алгоритм. Потенциальный научный вклад — совместная оценка качества долгосрочной памяти и inference-resource trade-offs на одном открытом локальном checkpoint и LongMemEval. Для заявления алгоритмической новизны необходимо сначала завершить систематический обзор и показать отличие от temporal retrieval, contextually-cued recall, AdaER и LongMemEval baselines.
