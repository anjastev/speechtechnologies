# Speech Technologies — Conference Validation (V2 remains unchanged)

**Тема:** Препознавање емоции од говор со фокус на детекција на стрес.

Овој пакет е насочена дополнителна експериментална фаза за CIIT, не нов GUI и не замена на постојните V2 модели. Идеалните бројки се цели, а не постигнати резултати. Ниту еден алгоритам не гарантира дека ќе ги достигне. Не користи тест-ознаки за избор на модел или праг.

## 1. Инсталација / стартување (Windows PowerShell)

1. Затвори го GUI ако работи. Отпакувај го ZIP-от **во главната проектна папка**, на пример `D:\faks\02-speech-technologies` (оваа папка мора веќе да има `data`, `reports/v2`, `models/v2`, `src`).
2. Користи го истиот Python environment со кој работеше V2. Нема нов download на WavLM и не ги извлекува повторно training embeddings.
3. Од PowerShell:

```powershell
cd D:\faks\02-speech-technologies
.\.venv\Scripts\Activate.ps1
python -u src/conference_validation/01_audit.py
python -u src/conference_validation/run.py all
```

Ако користиш друга локација, само промени го `cd`. Ако твојот environment е на друга локација, користи го неговиот python.exe наместо `python`.

Директно со environment без активирање:

```powershell
.\.venv\Scripts\python.exe -u src/conference_validation/run.py all
```

Потребни се истите V2 пакети: NumPy, pandas, scikit-learn, joblib, threadpoolctl, PyTorch, и librosa/soundfile за TESS-acoustic ако е избран хибриден модел. Не прави непотребен upgrade на scikit-learn или torch. Скриптите најчесто работат со 4 CPU threads. На машина со повеќе физички јадра може `--threads 6`; не гарантира побрз тренинг.

## 2. Скрипти по редослед

| Скрипта | Што прави |
|---|---|
| 01_audit.py | Согласност на V2 arrays со метаподатоци, 32/63 acoustic features, dimensions, finite values, групирани поделби и temporal keys. |
| 02_optimize_emotion.py | 3 residual мрежи (со/без corpus/class weighting, SSL/Hybrid, noise) и PCA+RBF SVC. Пет actor-grouped folds и два leave-one-corpus-out folds. |
| 03_optimize_mas.py | LR, ExtraTrees, PCA+RBF SVC, acoustic/SSL/hybrid, 5 grouped source-video folds. Избира threshold од train OOF. |
| 04_optimize_verbio.py | GRU5, GRU10, GRU15 (Huber loss), PCA+causal context Ridge со пет participant-grouped folds. Избира според OOF RMSE. |
| 05_frozen_evaluation.py | Само по freeze на сите три модели. TESS, повторно користени MAS/VerBIO holdouts, matching emotion OOF, per-class/confusion матрици, условен групиран bootstrap. |
| 06_summary.py | Измерени резултати во споредба со историската V2 и одделно со посакуваните и идеални цели. |

Ако сакаш поединечно:

```powershell
python -u src/conference_validation/01_audit.py
python -u src/conference_validation/02_optimize_emotion.py
python -u src/conference_validation/03_optimize_mas.py
python -u src/conference_validation/04_optimize_verbio.py
python -u src/conference_validation/05_frozen_evaluation.py
python -u src/conference_validation/06_summary.py
```

Ако те интересира побрз увид во стрес моделите, можеш прво да ги пуштиш 03 и 04; 05 бара сите три задачи. Профилот today е стандардниот и го ограничува grid-от; full додава варијанти и може да трае значително подолго. Избери профил **пред** евалуација; не пуштај full затоа што test резултатот од today бил низок.

## 3. Progress, ETA, паузирање

- Се прикажуваат процент по завршени folds, внатрешен процент по epoch за PyTorch, време и ETA. За scikit-learn fold процентот стои на тековниот fold додека estimator.fit заврши; тоа не е блокирање само по себе. Вкупниот процент е по фази, не точна процена на процесорско време.
- Секој завршен fold се запишува атомски како .npy, со partial fold_metrics.csv. Повторно стартување на истата задача со исти датотеки/код/profile ќе ги прескокне завршените folds. Прекин среде fold/epoch значи дека тој fold почнува одново. Checkpoint на секоја epoch не е имплементиран.
- Може да трае од десетици минути до неколку часа на CPU, зависно од процесорот и TESS acoustic extraction. Нема сигурна гаранција за завршување денес.
- Ако прекинеш за време на 05, продолжи со 05 и потоа 06, а не all. Скриптата спречува ново тјунирање на истиот profile по започната евалуација. Не бриши freeze датотеки за да избираш според тестот.
- После train, финалните избрани модели се запишуваат со SHA-256. Нема промена во модели/models/v2, data или reports/v2.

## 4. Клучни предуслови

Се користат датотеките кои ги создадоа V2 скриптите, вклучувајќи:

- `reports/v2/emotion_hybrid.npy`, `hybrid_manifest.csv`, `emotion_acoustic.csv`
- `data/processed/COMBINED/wav2vec2/embedding_variants/WavLM_base_plus/{CREMA-D,RAVDESS}/mean_std_1536.npy` + metadata.csv
- `data/processed/MAS/mas_train_group_split.csv`, `mas_test_group_split.csv`
- `data/processed/VerBIO/regression/verbio_regression_{train,test}.csv`, `verbio_regression_feature_columns.txt`
- `reports/v2/advanced/{mas,verbio}_ssl.npy` и соодветните `*_manifest.csv`
- `data/processed/TESS/WavLM_base_plus/embeddings.npy` и metadata.csv
- `data/raw/TESS` и `src/common_features.py` ако е избран hybrid за емоции. Само TESS акустичките features може да се извлечат (се кешираат еден по еден).

Ако аудитот не помине: не менувај метаподатоци и не бриши редови. Провери го оригиналниот V2 cache/schema. Не е потребно ново тренирање на WavLM. ZIP-от не содржи raw datasets ниту стварни модели.

## 5. Методологија и ограничувања

- Emotion: selection score = 70% pooled actor-grouped OOF Macro F1 + 30% просечен RAVDESS↔CREMA-D leave-one-corpus-out Macro F1. Ова е намерен избор за баланс во-домен/генерализација; не гарантира подобар TESS.
- MAS: OOF Macro F1 одредува модел и threshold. Ties се решаваат според баланс на recall/specificity и близина до 0.5. SVC scores се нормализирани decision scores, **не калибрирани веројатности**.
- VerBIO: causal context од сегашниот и претходни contiguous 5 s windows, 25/50/75 s номинално, без идни прозорци и без премин меѓу participant/session/recording. На почеток или gap се повторува најраниот достапен соседен прозорец. Кај GRU се спојуваат последна, средна temporal state и тековна проекција; споредба со регресија на каузални summary features.
- Еднакво тежински ансамбли на два или сите кандидати се оценуваат само со развојни OOF предвидувања. Изборот на архитектура, прагови и ансамбли врз истите OOF folds значи дека OOF бројките се развојни, не непристрасна независна оценка. Не се прави nested CV.
- TESS, MAS и VerBIO тестовите се претходно користени во V1/V2. Независни од fit, но не недопрени. За тврд научен заклучок треба нов независен тест или nested evaluation. TESS има само две говорнички; не се пресметува bootstrap интервал врз толку мал број групи.
- Нов IEMOCAP stress тест не е вклучен: IEMOCAP нема директни stress labels, а нова V2/GRU анализа бара компатибилни WavLM embeddings од IEMOCAP и контекст. Не претставувај корелација со VAD како stress accuracy.
- Не се заменува GUI: прво спореди реални резултати и избери модел со професорката, потоа адаптација на inference preprocess и test plan.
- Сите метрики се пресметуваат од вистински предвидувања. Целите се во `aspirational_targets.json`. Нема измислени резултати.

## 6. Што да ми пратиш после извршувањето

Главна папка: `reports/conference_validation/today`.

- `audit.csv`
- `emotion_selection.json`, `mas_selection.json`, `verbio_selection.json`
- `evaluation/goal_comparison.csv`, `summary.md`, prediction и confusion CSV
- `*/<run-id>/selection_ranking.csv` и `fold_metrics.csv`

Најлесно (откако ќе заврши 06):

```powershell
Compress-Archive -Path reports\conference_validation\today\* -DestinationPath conference_validation_results.zip -Force
```

Ако има многу TESS .npy cache датотеки, испрати само audit, selection JSON, evaluation и ranking CSV; не мора целата папка.

## 7. Верификација на пакетот

Python синтакса и synthetic smoke test за sklearn (emotion, MAS, regression, group splits, fold predictions, selection и model export) се проверени. PyTorch не беше достапен во околината за изработка, па neural тренингот не е извршен таму. Не се тестирани реалните резултати на твојот компјутер. Можеш да го пробаш `python -u src/conference_validation/smoke_test.py` во твојата V2 venv; тој користи исклучиво синтетички податоци, вклучувајќи краток neural test ако PyTorch е инсталиран.
