# Последно подобрување — Говорни технологии / CIIT

**Тема:** „Препознавање емоции од говор со фокус на детекција на стрес“.

Ова е последен ограничен експеримент, само за Emotion Recognition и MAS. VerBIO останува замрзнат во `models/conference_validation/today` (GRU5 residual + GRU15 SSL Huber). Се споредува со претходната избрана архитектура преку зачуваните развојни OOF предвидувања и, за емоции, LOCO предвидувања.

**Нема гаранција за повисоки бројки.** Ако претходната конфигурација има подобар развоен резултат, се задржува. MAS може да го задржи својот претходен модел со нов праг избран само врз train OOF. Нема автоматска замена на GUI или V2 модели.

## 1. Инсталација и стартување

Оригиналниот `speech_conference_validation.zip` веќе треба да е отпакуван и неговиот today експеримент успешно завршен. Новиот ZIP го отпакуваш во истата главна проектна папка, НЕ во src/v2.

Во PowerShell:

```powershell
cd D:\faks\02-speech-technologies
Expand-Archive -Path "$env:USERPROFILE\Downloads\speech_final_optimization.zip" -DestinationPath "." -Force
.\.venv\Scripts\Activate.ps1
python -u src/final_optimization/run.py all --threads 4
```

По желба `--threads 6`, ако сакаш да користиш повеќе CPU јадра. Нема download на WavLM, повторно извлекување на training embeddings или тренирање на VerBIO. Новите GB features не се копираат. Потребни се истите пакети како V2, XGBoost и LightGBM се **опционални**: ако не се инсталирани или import не успее, тие кандидати се прескокнуваат пред selection. Не инсталирај нови верзии на старите dependencies само заради овој пакет.

Ако сакаш прво да провериш компатибилност на кодот без податоци:

```powershell
python -u src/final_optimization/smoke_test.py
```

## 2. Фази и новини

| Скрипта | Активност |
|---|---|
| 01_audit.py | Проверка на data/metadata, шифри на претходни модели, training fingerprint и точен претходен код. |
| 02_emotion.py | Четири фиксни кандидати: train-only actor nuisance suppression, utterance-level SSL block normalization, corpus/class/actor weighting, residual networks со mixup, domain-adversarial residual network, PCA/RBF. |
| 03_mas.py | Group-weighted LR, supervised feature selection, RBF SVM, ExtraTrees, shallow HistGradientBoosting, опционални XGBoost/LightGBM; cross-fitted Platt-style calibration и балансиран праг. |
| 04_frozen_evaluation.py | Оценува само претходно замрзнати модели; TESS и MAS (претходно користени тестови); идентичен emotion OOF. |
| 05_summary.py | V2, претходен експеримент, нов измерен резултат, посакувана и идеална цел. VerBIO претходниот резултат се пренесува непроменет и јасно обележан. |

Поединечно (ако треба да продолжиш некоја фаза):

```powershell
python -u src/final_optimization/01_audit.py
python -u src/final_optimization/02_emotion.py --threads 4
python -u src/final_optimization/03_mas.py --threads 4
python -u src/final_optimization/04_frozen_evaluation.py --threads 4
python -u src/final_optimization/05_summary.py
```

## 3. Како се избираат модели

### Emotion Recognition

- Пет actor-grouped folds + две leave-one-corpus-out поделби CREMA-D ↔ RAVDESS.
- SSL block normalization е по индивидуална аудиоснимка. Не користи TESS статистики или test speaker labels.
- Насоките за потиснување на варијации меѓу говорници се учат само на train: се одземаат train class centroids, а потоа се извлекуваат главни насоки од actor residual centroids. Ист замрзнат трансформ се применува на validation / TESS. Не е директно препознавање или отстранување на идентитет и не гарантира робусност.
- Domain adversarial head користи corpus label од train; encoder гради репрезентација со gradient reversal. При LOCO каде има само еден training корпус adversarial loss е исклучен.
- Mixup е само меѓу training примери од ист корпус.
- Selection score = 0.70 × Macro F1 на групираниот OOF + 0.30 × просечен LOCO Macro F1.
- Се споредуваат претходниот замрзнат модел, единечни нови модели и еднакво тежински ансамбли. Избирањето врз истите development folds носи selection оптимизам; ова не е nested model selection.

### MAS Stress Detection

- Пет надворешни video-grouped development folds. Секој нов кандидат во секој outer train има **три inner video-grouped folds за score calibration**. Feature selection, стандардизација и class/group weighting се вклопуваат само на train во секој fit.
- Platt-style logistic calibration се учи од cross-fitted scores на outer-train, не од outer-validation. Full model calibration користи само групирани train scores. Калибрацијата не е независно потврдена.
- Selection и threshold objective = 0.60 × Macro F1 + 0.25 × min(recall, specificity) + 0.15 × ROC AUC. На тој начин се казнува лошата specificity и се бара баланс. Прагот се избира од здружениот train OOF, не од test. Се споредува и претходниот модел со истиот праг и со нов праг утврден исклучиво од train OOF.
- OOF scores за избор (вклучувајќи оптимизираниот праг) не се независна процена на performance.

## 4. Траење, напредок и продолжување

Се прикажуваат проценти, тековен fold, epoch, inner calibration fold и ETA. Групираните folds се зачувуваат атомски по завршувањето. Прекинување во средина на fold значи повторно тренирање на тој fold, но не и на веќе зачуваните folds. За scikit-learn/SVC нема процент по внатрешната итерација; ќе стои тековниот fold додека fit заврши.

Ориентационо на CPU: Emotion може да трае 30–100+ минути, MAS 10–40+ минути, evaluation зависи од TESS и дали се потребни нови акустички features. Нема VerBIO GRU тренинг; проценките не се измерени на твојот компјутер и можат да отстапуваат.

Кога ќе почне 04, создава freeze за избраните модели. Ако прекине во таа фаза, повторно пушти 04 па 05 (не all). Не бриши freeze за да тјунираш според holdout. Кешовите од претходниот TESS acoustic experiment се копираат во нова папка ако се потребни.

## 5. Излезни папки

- `reports/final_optimization/` — audit, selection, ranks, fold diagnostics, predictions, confusion и goal comparison.
- `models/final_optimization/` — само новите full-train модели, ако се избрани. Ако претходниот кандидат победи, selection референцира проверени стари artifacts.
- Постојните `reports/v2`, `models/v2`, `reports/conference_validation/today`, `models/conference_validation/today` и GUI не се менуваат.

По завршување, испрати ги излезите во чат:

```powershell
Get-Content reports\final_optimization\evaluation\goal_comparison.csv
Get-Content reports\final_optimization\emotion_selection.json
Get-Content reports\final_optimization\mas_selection.json
```

Ако сакаш ZIP, не вклучувај цел TESS acoustic cache. Многу е доволно:

```powershell
Compress-Archive -Path reports\final_optimization\evaluation\*,reports\final_optimization\*selection.json,reports\final_optimization\audit.csv -DestinationPath final_optimization_results.zip -Force
```

## 6. Методологија за трудот

TESS е надворешен по потекло, но неговите резултати се веќе видени. MAS/VerBIO тест-множествата се повторно користени. Новата експериментална дизајн-фаза доаѓа **по претходната евалуација**, значи овие резултати се exploratory и не се нова недопрена независна потврда. Не смеат да се претстават како test резултати на нов независен датасет. IEMOCAP нема директна stress ознака, па stress-VAD корелацијата не е stress accuracy. Потребна е посебна евалуација со независно означен стрес и/или недопрен corpus пред силни тврдења за генерализација. Целните бројки во aspirational_targets.json се само цели.

Остварувањето на посакуваните цели не се гарантира и **никогаш не се заменуваат измерените резултати со идеалните бројки**. Изборот на кандидат заклучен во selection.json е направен без читање на повторно користените test metrics. Временските и архитектурните промени на GUI, доколку треба, се следна одделна фаза по разгледување со професорката.

## 7. Проверка

Синтакса и synthetic smoke test за speaker-nuisance трансформацијата, PCA/RBF и сите достапни MAS sklearn модели со grouped calibration поминаа. Во околината за изработка немаше PyTorch, XGBoost или LightGBM; neural и optional booster тренинзите не беа извршени таму. Не се измерени нови performance резултати со оригиналниот датасет. Скриптата smoke_test.py може да ги провери дополнителните модели во твојата V2 venv.
