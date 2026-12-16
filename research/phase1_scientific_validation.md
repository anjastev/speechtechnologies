
# Phase 1 – Scientific Validation

## Research Topic

Speech Emotion Recognition and Stress Detection

## 1. Objective

The objective of Phase 1 was to audit the existing
research project and assess the methodological
validity of the experimental pipeline before
preparing a scientific conference paper.

## 2. Completed Activities

- Project inventory
- Dataset inventory
- Feature validation
- Dataset partitioning audit
- Model inventory
- Experiment inventory
- Preliminary data leakage audit
- Reproducibility audit
- Evaluation metric inventory
- Source code review

## 3. Methodological Strengths

The reviewed experimental scripts implement:

- Actor-grouped evaluation for RAVDESS and CREMA-D.
- Group-aware evaluation for combined emotion datasets.
- Source-video grouped evaluation for MAS.
- Participant-independent evaluation for VerBIO.
- Grouped cross-validation.
- Pipeline-based feature scaling.
- Pipeline-based feature selection.
- Training-set hyperparameter optimization.
- External emotion recognition evaluation using TESS.

## 4. Identified Limitations

- MLP internal early stopping does not explicitly
  enforce actor-independent validation.
- Final deployment model training accuracy must
  not be interpreted as independent test accuracy.
- Model selection and final evaluation protocols
  must be clearly distinguished.
- Source-video independence does not necessarily
  guarantee speaker independence.
- IEMOCAP stress predictions represent exploratory
  analysis rather than supervised stress validation.
- Automated leakage checks do not establish the
  complete absence of data leakage.
- Missing metadata values require verification
  against the actual model input features.

## 5. Experimental Research Components

### E1 – Speech Emotion Recognition

Datasets:
- RAVDESS
- CREMA-D

### E2 – External Emotion Recognition Evaluation

Dataset:
- TESS

### E3 – Binary Stress Classification

Dataset:
- MAS

### E4 – Continuous Stress Regression

Dataset:
- VerBIO

### E5 – Exploratory Emotion–Stress Analysis

Dataset:
- IEMOCAP

## 6. Reproducibility

The project contains saved training scripts,
trained models, processed datasets, model metadata
and experimental reports.

Full computational reproducibility has not yet
been independently verified through rerunning
all original experiments.

## 7. Conclusion

The source code review supports the use of
group-aware evaluation and pipeline-based
preprocessing in the principal experiments.

The project provides a suitable foundation for
systematic experimental result analysis and
comparison with published scientific literature.

Remaining methodological limitations will be
documented and investigated during subsequent
research phases.

## 8. Status

Phase 1 audit and source code review completed.

Outstanding scientific validation items will be
tracked during Phase 2 and subsequent experiments.
