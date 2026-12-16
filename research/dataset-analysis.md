# Dataset Analysis

## Speech Emotion Recognition with a Focus on Stress Detection

### 1. Introduction

The selection of appropriate audio datasets is an important step in developing a Speech Emotion Recognition and Stress Detection system. The datasets must contain suitable audio recordings, reliable annotations, sufficient speaker diversity, and clearly defined labels.

For this project, three datasets will be investigated: RAVDESS, CREMA-D, and SUSAS. RAVDESS and CREMA-D will be considered for emotion recognition, while SUSAS will be investigated for stress-related speech analysis.

### 2. RAVDESS Dataset

The Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS) is an emotional speech and song dataset containing recordings from 24 professional actors, including 12 female and 12 male speakers.

The speech-only audio subset contains 1,440 WAV recordings. The dataset includes eight emotional categories:

- Neutral
- Calm
- Happy
- Sad
- Angry
- Fearful
- Disgust
- Surprised

The audio recordings are provided in 16-bit WAV format with a sampling rate of 48 kHz.

Each recording has a structured filename containing information about the modality, vocal channel, emotion, emotional intensity, statement, repetition, and actor identifier. This allows the emotion labels and speaker information to be extracted programmatically.

**Advantages:**
- Clearly structured emotion labels.
- Consistent recording conditions.
- Balanced representation of male and female actors.
- Suitable for initial SER experiments.

**Limitations:**
- Relatively small number of speakers.
- Recordings contain predefined statements rather than spontaneous conversation.
- No dedicated stress/non-stress labels.

Source: Livingstone, S. R., and Russo, F. A. (2018). The Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS). https://zenodo.org/records/1188976

### 3. CREMA-D Dataset

The Crowd-sourced Emotional Multimodal Actors Dataset (CREMA-D) contains 7,442 audio-visual recordings from 91 actors, including 48 male and 43 female speakers.

The dataset includes six emotional categories:

- Anger
- Disgust
- Fear
- Happy
- Neutral
- Sad

The recordings consist of predefined sentences spoken with different emotional expressions and intensity levels. The emotional labels were collected through evaluations by 2,443 participants.

The audio recordings are available in WAV format. The commonly used audio release is sampled at 16 kHz.

**Advantages:**
- Larger number of speakers compared with RAVDESS.
- Greater speaker diversity.
- Multiple emotion categories.
- Useful for evaluating model performance across different speakers.

**Limitations:**
- Emotion annotations are based on human perception and may contain ambiguity.
- Recordings use predefined sentences.
- No dedicated stress/non-stress labels.

Source: Cao, H. et al. (2014). CREMA-D: Crowd-sourced Emotional Multimodal Actors Dataset. IEEE Transactions on Affective Computing, 5(4), 377–390. https://doi.org/10.1109/TAFFC.2014.2336244

### 4. SUSAS Dataset

Speech Under Simulated and Actual Stress (SUSAS) is a speech corpus developed for investigating speech characteristics under different stress and emotional conditions.

The dataset contains recordings from 32 speakers and more than 16,000 utterances. It is divided into four domains representing different stress and emotional conditions.

The recordings are provided as single-channel PCM audio sampled at 8 kHz.

SUSAS is particularly relevant to the stress detection component of this project because it provides speech recorded under different simulated and actual stress conditions.

**Advantages:**
- Specifically designed for research involving stress-related speech.
- More than 16,000 utterances.
- Different recording domains and speaking conditions.
- Relevant for investigating acoustic changes under stress.

**Limitations:**
- Access is managed through the Linguistic Data Consortium.
- Licensing and availability must be checked before implementation.
- The original recording conditions and annotations require careful examination before defining binary stress/non-stress labels.

Source: Hansen, J. H. L. (1999). SUSAS – Speech Under Simulated and Actual Stress. LDC99S78. https://catalog.ldc.upenn.edu/LDC99S78

### 5. Dataset Comparison

| Criterion | RAVDESS | CREMA-D | SUSAS |
|---|---|---|---|
| Number of speakers | 24 | 91 | 32 |
| Number of recordings | 1,440 speech recordings | 7,442 | 16,000+ utterances |
| Main purpose | Emotion recognition | Emotion recognition | Stress-related speech research |
| Emotion labels | 8 categories | 6 categories | Multiple conditions |
| Stress labels | No dedicated labels | No dedicated labels | Stress-related conditions |
| Audio format | WAV | WAV | PCM |
| Sampling rate | 48 kHz | 16 kHz in commonly used audio release | 8 kHz |
| Primary project use | SER | SER | Stress Detection |

### 6. Proposed Dataset Selection

Based on the initial analysis, the following dataset selection is proposed:

**Speech Emotion Recognition:**
- RAVDESS will be used as the primary dataset for initial emotion recognition experiments.
- CREMA-D will be used as an additional dataset for evaluating model performance with a larger and more diverse group of speakers.

**Stress Detection:**
- SUSAS will be investigated as the primary candidate for stress-related speech classification.
- If access is unavailable or its annotations are unsuitable for the planned classification task, an alternative dataset will be investigated.

The datasets will initially be processed and evaluated separately. Their differences in recording conditions, speaker populations, audio formats, and annotation schemes must be considered before any cross-dataset comparison or combined training.

### 7. Conclusion

The initial analysis indicates that RAVDESS and CREMA-D are suitable candidates for the Speech Emotion Recognition component, while SUSAS is a promising candidate for the separate Stress Detection component.

The final selection will depend on dataset accessibility, annotation quality, licensing conditions, and the feasibility of the planned experiments.

The next step will be to obtain the selected datasets, inspect their directory structures and metadata, and prepare them for audio preprocessing and feature extraction.