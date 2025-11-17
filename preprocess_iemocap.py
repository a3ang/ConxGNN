"""
IEMOCAP 데이터셋 전처리 스크립트

이 스크립트는 raw IEMOCAP 데이터를 ConxGNN 프레임워크에서 사용할 수 있는 형식으로 변환합니다.

필요한 특징 추출:
1. 텍스트: BERT/RoBERTa 임베딩 (768차원)
2. 오디오: openSMILE/LibROSA 특징 (100차원)
3. 비주얼: OpenFace/3DCNN 특징 (512차원)

데이터 구조:
{
    "train": [dialog1, dialog2, ...],
    "dev": [dialog1, dialog2, ...],
    "test": [dialog1, dialog2, ...]
}

각 dialog는:
{
    "text": [[embedding], ...],      # 각 utterance의 텍스트 임베딩
    "audio": [[features], ...],      # 각 utterance의 오디오 특징
    "visual": [[features], ...],     # 각 utterance의 비주얼 특징
    "speakers": ["M", "F", ...],     # 화자 ID
    "labels": [0, 1, 2, ...],        # 감정 레이블 (0-5)
    "sentence": "dialog sentences"   # 원본 텍스트
}
"""

import os
import pickle
import numpy as np
import torch
from pathlib import Path
from typing import List, Dict, Any
import json

# 감정 레이블 매핑 (IEMOCAP 6-class)
EMOTION_LABELS = {
    "hap": 0,  # happy
    "sad": 1,  # sad
    "neu": 2,  # neutral
    "ang": 3,  # angry
    "exc": 4,  # excited
    "fru": 5   # frustrated
}

# IEMOCAP 4-class 버전
EMOTION_LABELS_4 = {
    "hap": 0,  # happy (hap + exc 합쳐짐)
    "sad": 1,  # sad
    "neu": 2,  # neutral
    "ang": 3   # angry
}


class IEMOCAPPreprocessor:
    """IEMOCAP 데이터셋 전처리 클래스"""

    def __init__(self,
                 iemocap_root: str,
                 output_dir: str = "./data/iemocap",
                 num_classes: int = 6):
        """
        Args:
            iemocap_root: IEMOCAP 데이터셋 루트 디렉토리 경로
            output_dir: 전처리된 데이터를 저장할 디렉토리
            num_classes: 감정 클래스 수 (4 or 6)
        """
        self.iemocap_root = Path(iemocap_root)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.num_classes = num_classes
        self.emotion_labels = EMOTION_LABELS if num_classes == 6 else EMOTION_LABELS_4

    def extract_text_features(self, text: str) -> np.ndarray:
        """
        텍스트에서 BERT 임베딩 추출 (768차원)

        실제 구현시 다음 중 하나 사용:
        - transformers.BertModel
        - sentence-transformers
        - 사전 추출된 임베딩 파일
        """
        # TODO: 실제 BERT 모델로 교체 필요
        # 예시:
        # from transformers import BertTokenizer, BertModel
        # tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
        # model = BertModel.from_pretrained('bert-base-uncased')
        # inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True)
        # outputs = model(**inputs)
        # embedding = outputs.last_hidden_state.mean(dim=1).detach().numpy()

        # 임시 더미 데이터 (실제로는 BERT 임베딩 사용)
        return np.random.randn(768).astype(np.float32)

    def extract_audio_features(self, audio_path: str) -> np.ndarray:
        """
        오디오 파일에서 특징 추출 (100차원)

        권장 라이브러리:
        - openSMILE: IS09/IS10 emotion features
        - LibROSA: MFCC, spectral features, prosodic features
        - PyAudioAnalysis
        """
        # TODO: 실제 오디오 특징 추출기로 교체 필요
        # 예시:
        # import librosa
        # y, sr = librosa.load(audio_path, sr=16000)
        #
        # # 다양한 특징 추출
        # mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        # spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
        # spectral_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
        # zero_crossing_rate = librosa.feature.zero_crossing_rate(y)
        #
        # # 통계량 계산 (mean, std, max, min 등)
        # features = np.concatenate([
        #     np.mean(mfcc, axis=1),
        #     np.std(mfcc, axis=1),
        #     # ... 총 100차원이 되도록 조합
        # ])

        # 임시 더미 데이터
        return np.random.randn(100).astype(np.float32)

    def extract_visual_features(self, video_path: str) -> np.ndarray:
        """
        비디오/모캡 데이터에서 특징 추출 (512차원)

        권장 방법:
        1. OpenFace: 얼굴 행동 단위(AU), 얼굴 랜드마크, 포즈
        2. 3D-CNN: 사전 학습된 모델 (C3D, I3D, ResNet3D)
        3. MediaPipe: 얼굴/포즈/손 추적
        4. Mocap 센서 데이터: 관절 각도, 위치, 속도
        """
        # TODO: 실제 비주얼 특징 추출기로 교체 필요
        # 예시 (OpenFace):
        # import subprocess
        # # OpenFace 실행
        # cmd = f"FeatureExtraction -f {video_path} -out_dir ./openface_output"
        # subprocess.run(cmd.split())
        # # CSV 파일 읽기
        # features = pd.read_csv("./openface_output/features.csv")
        # # 필요한 특징 선택 및 평균화
        # selected_features = features[['AU01_r', 'AU02_r', ...]]  # 512차원

        # 임시 더미 데이터
        return np.random.randn(512).astype(np.float32)

    def parse_iemocap_data(self) -> Dict[str, List[Dict]]:
        """
        IEMOCAP 원본 데이터 파싱

        IEMOCAP 구조:
        - Session1/
          - dialog/
            - EmoEvaluation/
            - transcriptions/
          - sentences/
            - wav/
        """
        data = {"train": [], "dev": [], "test": []}

        # IEMOCAP의 5개 세션 처리
        sessions = ["Session1", "Session2", "Session3", "Session4", "Session5"]

        # 일반적인 분할: Session 1-4는 train, Session 5는 test
        # 또는 사용자 정의 분할 적용
        train_sessions = sessions[:4]
        test_sessions = [sessions[4]]

        print("IEMOCAP 데이터 파싱 중...")

        for session in sessions:
            session_path = self.iemocap_root / session
            if not session_path.exists():
                print(f"Warning: {session} not found, skipping...")
                continue

            split = "train" if session in train_sessions else "test"

            # 각 세션의 대화 처리
            dialogs = self._process_session(session_path)
            data[split].extend(dialogs)

        # dev set 생성 (train에서 10% 분할)
        if len(data["train"]) > 0:
            split_idx = int(len(data["train"]) * 0.9)
            data["dev"] = data["train"][split_idx:]
            data["train"] = data["train"][:split_idx]

        print(f"데이터 분할 완료:")
        print(f"  Train: {len(data['train'])} dialogs")
        print(f"  Dev: {len(data['dev'])} dialogs")
        print(f"  Test: {len(data['test'])} dialogs")

        return data

    def _process_session(self, session_path: Path) -> List[Dict]:
        """단일 세션 처리"""
        dialogs = []

        # 예시: 실제 IEMOCAP 구조에 맞게 수정 필요
        # 이 부분은 IEMOCAP의 실제 디렉토리 구조에 따라 달라집니다

        # TODO: 실제 구현
        # 1. 레이블 파일 읽기 (.txt)
        # 2. 오디오 파일 찾기 (.wav)
        # 3. 비디오 파일 찾기 (.avi)
        # 4. 전사 파일 읽기 (.txt)
        # 5. 대화별로 그룹화

        # 더미 데이터 생성 (실제로는 위의 과정 수행)
        dialog = self._create_dummy_dialog()
        dialogs.append(dialog)

        return dialogs

    def _create_dummy_dialog(self) -> Dict:
        """
        더미 대화 데이터 생성 (테스트용)
        실제 사용시 실제 데이터로 교체 필요
        """
        num_utterances = np.random.randint(3, 10)  # 대화당 3-10개 발화

        dialog = {
            "text": [],
            "audio": [],
            "visual": [],
            "speakers": [],
            "labels": [],
            "sentence": ""
        }

        sentences = []
        for i in range(num_utterances):
            # 텍스트 임베딩
            text_emb = self.extract_text_features(f"utterance {i}")
            dialog["text"].append(text_emb.tolist())

            # 오디오 특징
            audio_feat = self.extract_audio_features("")
            dialog["audio"].append(audio_feat.tolist())

            # 비주얼 특징
            visual_feat = self.extract_visual_features("")
            dialog["visual"].append(visual_feat.tolist())

            # 화자 (M 또는 F)
            speaker = np.random.choice(["M", "F"])
            dialog["speakers"].append(speaker)

            # 감정 레이블
            label = np.random.randint(0, self.num_classes)
            dialog["labels"].append(label)

            sentences.append(f"Utterance {i} from speaker {speaker}")

        dialog["sentence"] = " ".join(sentences)

        return dialog

    def save_data(self, data: Dict, filename: str = "data_iemocap.pkl"):
        """전처리된 데이터를 pickle 파일로 저장"""
        output_path = self.output_dir / filename

        with open(output_path, "wb") as f:
            pickle.dump(data, f)

        print(f"\n데이터 저장 완료: {output_path}")

        # 통계 출력
        self._print_statistics(data)

    def _print_statistics(self, data: Dict):
        """데이터셋 통계 출력"""
        print("\n=== 데이터셋 통계 ===")
        for split in ["train", "dev", "test"]:
            total_utterances = sum(len(d["labels"]) for d in data[split])
            print(f"\n{split.upper()}:")
            print(f"  대화 수: {len(data[split])}")
            print(f"  총 발화 수: {total_utterances}")

            # 감정별 분포
            emotion_counts = {i: 0 for i in range(self.num_classes)}
            for dialog in data[split]:
                for label in dialog["labels"]:
                    emotion_counts[label] += 1

            print(f"  감정별 분포:")
            emotion_names = list(self.emotion_labels.keys())
            for i, count in emotion_counts.items():
                print(f"    {emotion_names[i]}: {count}")

    def preprocess(self):
        """전체 전처리 파이프라인 실행"""
        print("IEMOCAP 데이터 전처리 시작...")

        # 1. 데이터 파싱
        data = self.parse_iemocap_data()

        # 2. 데이터 저장
        self.save_data(data)

        print("\n전처리 완료!")
        return data


def main():
    """메인 실행 함수"""
    import argparse

    parser = argparse.ArgumentParser(description="IEMOCAP 데이터셋 전처리")
    parser.add_argument(
        "--iemocap_root",
        type=str,
        required=True,
        help="IEMOCAP 데이터셋 루트 디렉토리 경로"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./data/iemocap",
        help="출력 디렉토리 (기본값: ./data/iemocap)"
    )
    parser.add_argument(
        "--num_classes",
        type=int,
        default=6,
        choices=[4, 6],
        help="감정 클래스 수 (기본값: 6)"
    )

    args = parser.parse_args()

    # 전처리 실행
    preprocessor = IEMOCAPPreprocessor(
        iemocap_root=args.iemocap_root,
        output_dir=args.output_dir,
        num_classes=args.num_classes
    )

    preprocessor.preprocess()


if __name__ == "__main__":
    main()
