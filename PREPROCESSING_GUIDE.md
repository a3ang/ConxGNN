# IEMOCAP 데이터셋 전처리 가이드

이 문서는 IEMOCAP 데이터셋을 ConxGNN 프레임워크에서 사용할 수 있도록 전처리하는 방법을 설명합니다.

## 📋 목차

1. [필요 사항](#필요-사항)
2. [데이터 구조](#데이터-구조)
3. [전처리 단계](#전처리-단계)
4. [사용 방법](#사용-방법)
5. [커스터마이징](#커스터마이징)

---

## 필요 사항

### 1. IEMOCAP 데이터셋

- **다운로드**: [USC IEMOCAP](https://sail.usc.edu/iemocap/)에서 신청 후 다운로드
- **구조**:
  ```
  IEMOCAP_full_release/
  ├── Session1/
  │   ├── dialog/
  │   │   ├── EmoEvaluation/
  │   │   └── transcriptions/
  │   └── sentences/
  │       └── wav/
  ├── Session2/
  ├── Session3/
  ├── Session4/
  └── Session5/
  ```

### 2. Python 라이브러리

필수 라이브러리 설치:

```bash
# 기본 라이브러리
pip install numpy pandas scipy

# 텍스트 임베딩 (BERT)
pip install transformers torch

# 오디오 특징 추출
pip install librosa soundfile audioread

# 비디오/비주얼 특징 추출 (선택 사항)
pip install opencv-python mediapipe

# 또는 모두 한번에:
pip install -r preprocessing_requirements.txt
```

---

## 데이터 구조

### 입력 형식 (IEMOCAP Raw)

- **오디오**: `.wav` 파일
- **비디오**: `.avi` 파일 (일부 세션)
- **전사**: `.txt` 텍스트 파일
- **레이블**: `EmoEvaluation/*.txt` 감정 어노테이션

### 출력 형식 (Pickle)

```python
{
    "train": [dialog1, dialog2, ...],
    "dev": [dialog1, dialog2, ...],
    "test": [dialog1, dialog2, ...]
}
```

각 dialog의 구조:

```python
{
    "text": [
        [768-dim embedding],  # utterance 1
        [768-dim embedding],  # utterance 2
        ...
    ],
    "audio": [
        [100-dim features],   # utterance 1
        [100-dim features],   # utterance 2
        ...
    ],
    "visual": [
        [512-dim features],   # utterance 1
        [512-dim features],   # utterance 2
        ...
    ],
    "speakers": ["M", "F", "M", ...],
    "labels": [0, 1, 2, ...],  # 0-5 for 6-class
    "sentence": "전체 대화 텍스트"
}
```

---

## 전처리 단계

### Step 1: 텍스트 임베딩 추출 (768차원)

**방법 1: BERT 사용**

```python
from transformers import BertTokenizer, BertModel
import torch

tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
model = BertModel.from_pretrained('bert-base-uncased')

def extract_text_embedding(text):
    inputs = tokenizer(text, return_tensors="pt",
                      padding=True, truncation=True, max_length=512)
    with torch.no_grad():
        outputs = model(**inputs)
    # [CLS] 토큰 임베딩 사용 또는 평균 풀링
    embedding = outputs.last_hidden_state[:, 0, :].squeeze()
    return embedding.numpy()  # shape: (768,)
```

**방법 2: RoBERTa 사용 (권장)**

```python
from transformers import RobertaTokenizer, RobertaModel

tokenizer = RobertaTokenizer.from_pretrained('roberta-base')
model = RobertaModel.from_pretrained('roberta-base')

# 사용법은 BERT와 동일
```

### Step 2: 오디오 특징 추출 (100차원)

**방법 1: openSMILE (권장)**

```bash
# openSMILE 다운로드
wget https://github.com/audeering/opensmile/releases/download/v3.0.0/opensmile-3.0-linux-x64.tar.gz
tar -xzf opensmile-3.0-linux-x64.tar.gz

# 특징 추출
./opensmile-3.0-linux-x64/bin/SMILExtract \
  -C ./opensmile-3.0-linux-x64/config/is09-13/IS09_emotion.conf \
  -I input.wav \
  -O output.csv
```

**방법 2: LibROSA**

```python
import librosa
import numpy as np

def extract_audio_features(wav_path, target_dim=100):
    # 오디오 로드
    y, sr = librosa.load(wav_path, sr=16000)

    # 다양한 특징 추출
    # 1. MFCC (13차원 x 통계량 4개 = 52차원)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    mfcc_features = np.concatenate([
        np.mean(mfcc, axis=1),
        np.std(mfcc, axis=1),
        np.max(mfcc, axis=1),
        np.min(mfcc, axis=1)
    ])

    # 2. Spectral features (24차원)
    spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    spectral_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
    spectral_bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)
    zcr = librosa.feature.zero_crossing_rate(y)

    spectral_features = np.concatenate([
        np.mean(spectral_centroid, axis=1),
        np.std(spectral_centroid, axis=1),
        np.mean(spectral_rolloff, axis=1),
        np.std(spectral_rolloff, axis=1),
        np.mean(spectral_bandwidth, axis=1),
        np.std(spectral_bandwidth, axis=1),
        np.mean(zcr, axis=1),
        np.std(zcr, axis=1)
    ])

    # 3. Chroma features (12차원)
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    chroma_features = np.mean(chroma, axis=1)

    # 4. RMS energy (2차원)
    rms = librosa.feature.rms(y=y)
    rms_features = np.array([np.mean(rms), np.std(rms)])

    # 5. Tempo (2차원)
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    tempo_features = np.array([tempo, 0])  # 패딩

    # 모두 결합 (총 92차원 -> 100차원으로 패딩 또는 조정)
    all_features = np.concatenate([
        mfcc_features,      # 52
        spectral_features,  # 8
        chroma_features,    # 12
        rms_features,       # 2
        tempo_features      # 2
    ])

    # 100차원으로 패딩 또는 자르기
    if len(all_features) < target_dim:
        all_features = np.pad(all_features,
                             (0, target_dim - len(all_features)))
    else:
        all_features = all_features[:target_dim]

    return all_features.astype(np.float32)
```

### Step 3: 비주얼/모캡 특징 추출 (512차원)

**방법 1: OpenFace (권장)**

```bash
# OpenFace 설치
git clone https://github.com/TadasBaltrusaitis/OpenFace.git
cd OpenFace
./download_models.sh
./install.sh

# 특징 추출
./build/bin/FeatureExtraction -f video.avi -out_dir ./output
```

OpenFace 출력에서 특징 선택:

```python
import pandas as pd

def extract_visual_features_openface(csv_path, target_dim=512):
    df = pd.read_csv(csv_path)

    # Action Units (17개 x 2 = 34차원)
    au_cols = [c for c in df.columns if c.startswith('AU') and c.endswith('_r')]

    # Facial landmarks (68개 x 2D = 136차원)
    landmark_cols = [c for c in df.columns if 'x_' in c or 'y_' in c]

    # Gaze (4차원)
    gaze_cols = [c for c in df.columns if 'gaze' in c.lower()]

    # Head pose (6차원: 3 rotation + 3 translation)
    pose_cols = [c for c in df.columns if 'pose' in c.lower()]

    # 통계량 계산 (평균)
    features = []
    for col_list in [au_cols, landmark_cols[:50], gaze_cols, pose_cols]:
        if col_list:
            features.extend(df[col_list].mean().values)

    features = np.array(features)

    # 512차원으로 조정
    if len(features) < target_dim:
        features = np.pad(features, (0, target_dim - len(features)))
    else:
        features = features[:target_dim]

    return features.astype(np.float32)
```

**방법 2: MediaPipe**

```python
import mediapipe as mp
import cv2
import numpy as np

def extract_visual_features_mediapipe(video_path, target_dim=512):
    mp_face_mesh = mp.solutions.face_mesh
    mp_pose = mp.solutions.pose

    cap = cv2.VideoCapture(video_path)

    face_features = []
    pose_features = []

    with mp_face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        min_detection_confidence=0.5) as face_mesh, \
         mp_pose.Pose(
        static_image_mode=False,
        min_detection_confidence=0.5) as pose:

        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                break

            # 얼굴 랜드마크
            face_results = face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if face_results.multi_face_landmarks:
                landmarks = face_results.multi_face_landmarks[0]
                face_coords = [[lm.x, lm.y, lm.z] for lm in landmarks.landmark]
                face_features.append(np.array(face_coords).flatten())

            # 포즈 랜드마크
            pose_results = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if pose_results.pose_landmarks:
                landmarks = pose_results.pose_landmarks
                pose_coords = [[lm.x, lm.y, lm.z] for lm in landmarks.landmark]
                pose_features.append(np.array(pose_coords).flatten())

    cap.release()

    # 프레임별 특징을 평균내어 단일 벡터로 만들기
    if face_features:
        face_avg = np.mean(face_features, axis=0)
    else:
        face_avg = np.zeros(468 * 3)  # 468 landmarks x 3 coords

    if pose_features:
        pose_avg = np.mean(pose_features, axis=0)
    else:
        pose_avg = np.zeros(33 * 3)  # 33 landmarks x 3 coords

    # 결합 및 차원 축소
    combined = np.concatenate([face_avg, pose_avg])

    # 512차원으로 축소 (PCA 또는 간단한 선택)
    if len(combined) > target_dim:
        # 균등하게 샘플링
        indices = np.linspace(0, len(combined)-1, target_dim, dtype=int)
        features = combined[indices]
    else:
        features = np.pad(combined, (0, target_dim - len(combined)))

    return features.astype(np.float32)
```

**방법 3: 사전 추출된 특징 사용**

많은 연구에서 이미 추출된 IEMOCAP 특징을 제공합니다:
- [CMU-MultimodalSDK](https://github.com/A2Zadeh/CMU-MultimodalSDK)
- 논문 supplementary materials

---

## 사용 방법

### 기본 사용법

```bash
# 1. 전처리 스크립트 실행
python preprocess_iemocap.py \
    --iemocap_root /path/to/IEMOCAP_full_release \
    --output_dir ./data/iemocap \
    --num_classes 6

# 2. 전처리 완료 확인
ls ./data/iemocap/
# 출력: data_iemocap.pkl

# 3. 학습 시작
python train.py configs/iemocap6.yaml
```

### 고급 옵션

```bash
# 4-class 감정 분류용 전처리
python preprocess_iemocap.py \
    --iemocap_root /path/to/IEMOCAP_full_release \
    --output_dir ./data/iemocap_4 \
    --num_classes 4

# 커스텀 분할 적용 (코드 수정 필요)
# preprocess_iemocap.py에서 train_sessions, test_sessions 수정
```

---

## 커스터마이징

### 1. 특징 추출 방법 변경

`preprocess_iemocap.py`에서 다음 메서드를 수정:

```python
def extract_text_features(self, text: str):
    # 여기에 실제 BERT/RoBERTa 코드 추가
    pass

def extract_audio_features(self, audio_path: str):
    # 여기에 실제 librosa/openSMILE 코드 추가
    pass

def extract_visual_features(self, video_path: str):
    # 여기에 실제 OpenFace/MediaPipe 코드 추가
    pass
```

### 2. 데이터 분할 변경

```python
def parse_iemocap_data(self):
    # 커스텀 분할 로직
    train_sessions = ["Session1", "Session2", "Session3"]
    dev_sessions = ["Session4"]
    test_sessions = ["Session5"]
    # ...
```

### 3. 감정 레이블 커스터마이징

```python
# 원하는 감정만 선택
EMOTION_LABELS_CUSTOM = {
    "hap": 0,
    "sad": 1,
    "ang": 2
}
```

---

## 검증

전처리된 데이터 확인:

```python
import pickle

# 데이터 로드
with open('./data/iemocap/data_iemocap.pkl', 'rb') as f:
    data = pickle.load(f)

# 구조 확인
print("Splits:", data.keys())  # dict_keys(['train', 'dev', 'test'])
print("Train dialogs:", len(data['train']))
print("First dialog keys:", data['train'][0].keys())

# 차원 확인
sample = data['train'][0]
print("Text shape:", len(sample['text'][0]))      # 768
print("Audio shape:", len(sample['audio'][0]))    # 100
print("Visual shape:", len(sample['visual'][0]))  # 512
```

---

## 문제 해결

### Q1: "IEMOCAP 데이터셋을 어디서 구하나요?"

A: USC 웹사이트에서 신청서를 작성하고 승인을 받아야 합니다:
- https://sail.usc.edu/iemocap/iemocap_release.htm

### Q2: "메모리 부족 에러가 발생합니다"

A: 배치 단위로 처리하거나 작은 세션부터 시작:

```python
# 한 세션씩 처리
for session in ["Session1"]:
    # process...
```

### Q3: "OpenFace 설치가 어렵습니다"

A: Docker 이미지 사용:

```bash
docker pull algebr/openface:latest
docker run -it --rm -v /path/to/videos:/videos algebr/openface
```

### Q4: "차원이 맞지 않습니다"

A: NumPy로 차원 조정:

```python
# 패딩
features = np.pad(features, (0, target_dim - len(features)))

# 자르기
features = features[:target_dim]
```

---

## 참고 자료

1. **IEMOCAP 논문**:
   - Busso et al. (2008) "IEMOCAP: Interactive emotional dyadic motion capture database"

2. **Feature Extraction**:
   - BERT: https://huggingface.co/bert-base-uncased
   - LibROSA: https://librosa.org/
   - OpenFace: https://github.com/TadasBaltrusaitis/OpenFace

3. **관련 프로젝트**:
   - DialogueGCN: https://github.com/declare-lab/conv-emotion
   - M3Net: https://github.com/declare-lab/MELD

---

## 라이센스

IEMOCAP 데이터셋은 연구 목적으로만 사용 가능합니다.
