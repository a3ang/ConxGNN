"""
전처리된 IEMOCAP 데이터 검증 스크립트

사용법:
    python verify_preprocessed_data.py --data_path ./data/iemocap/data_iemocap.pkl
"""

import pickle
import argparse
import numpy as np
from collections import Counter


def verify_data_structure(data):
    """데이터 구조 검증"""
    print("\n" + "="*60)
    print("1. 데이터 구조 검증")
    print("="*60)

    # 필수 키 확인
    required_splits = ['train', 'dev', 'test']
    for split in required_splits:
        if split not in data:
            print(f"❌ ERROR: '{split}' split이 없습니다!")
            return False
        else:
            print(f"✓ '{split}' split 존재 ({len(data[split])} dialogs)")

    return True


def verify_dialog_format(data):
    """대화 데이터 형식 검증"""
    print("\n" + "="*60)
    print("2. 대화 형식 검증")
    print("="*60)

    required_keys = ['text', 'audio', 'visual', 'speakers', 'labels', 'sentence']

    for split in ['train', 'dev', 'test']:
        if len(data[split]) == 0:
            print(f"⚠️  WARNING: {split} split이 비어있습니다!")
            continue

        # 첫 번째 대화 샘플 검증
        sample = data[split][0]

        print(f"\n{split} split 첫 번째 대화:")
        for key in required_keys:
            if key not in sample:
                print(f"  ❌ '{key}' 키가 없습니다!")
                return False
            else:
                if isinstance(sample[key], list):
                    print(f"  ✓ '{key}': {len(sample[key])} items")
                else:
                    print(f"  ✓ '{key}': {type(sample[key])}")

    return True


def verify_dimensions(data):
    """임베딩 차원 검증"""
    print("\n" + "="*60)
    print("3. 특징 차원 검증")
    print("="*60)

    expected_dims = {
        'text': 768,
        'audio': 100,
        'visual': 512
    }

    all_valid = True

    for split in ['train', 'dev', 'test']:
        if len(data[split]) == 0:
            continue

        print(f"\n{split} split:")

        # 여러 샘플 확인
        for i, dialog in enumerate(data[split][:3]):  # 처음 3개 확인
            if len(dialog['text']) == 0:
                continue

            # 각 modality의 첫 번째 발화 차원 확인
            text_dim = len(dialog['text'][0])
            audio_dim = len(dialog['audio'][0])
            visual_dim = len(dialog['visual'][0])

            status_text = "✓" if text_dim == expected_dims['text'] else "❌"
            status_audio = "✓" if audio_dim == expected_dims['audio'] else "❌"
            status_visual = "✓" if visual_dim == expected_dims['visual'] else "❌"

            print(f"  Dialog {i}:")
            print(f"    {status_text} Text: {text_dim} (expected: {expected_dims['text']})")
            print(f"    {status_audio} Audio: {audio_dim} (expected: {expected_dims['audio']})")
            print(f"    {status_visual} Visual: {visual_dim} (expected: {expected_dims['visual']})")

            if text_dim != expected_dims['text'] or \
               audio_dim != expected_dims['audio'] or \
               visual_dim != expected_dims['visual']:
                all_valid = False

    return all_valid


def verify_labels(data, num_classes=6):
    """레이블 검증"""
    print("\n" + "="*60)
    print("4. 레이블 검증")
    print("="*60)

    emotion_names_6 = ['hap', 'sad', 'neu', 'ang', 'exc', 'fru']
    emotion_names_4 = ['hap', 'sad', 'neu', 'ang']
    emotion_names = emotion_names_6 if num_classes == 6 else emotion_names_4

    all_valid = True

    for split in ['train', 'dev', 'test']:
        if len(data[split]) == 0:
            continue

        print(f"\n{split} split:")

        # 모든 레이블 수집
        all_labels = []
        for dialog in data[split]:
            all_labels.extend(dialog['labels'])

        # 레이블 범위 확인
        min_label = min(all_labels) if all_labels else 0
        max_label = max(all_labels) if all_labels else 0

        if min_label < 0 or max_label >= num_classes:
            print(f"  ❌ 유효하지 않은 레이블 범위: [{min_label}, {max_label}] (expected: [0, {num_classes-1}])")
            all_valid = False
        else:
            print(f"  ✓ 레이블 범위: [{min_label}, {max_label}]")

        # 레이블 분포
        label_counts = Counter(all_labels)
        print(f"  총 발화 수: {len(all_labels)}")
        print(f"  레이블 분포:")
        for i in range(num_classes):
            count = label_counts.get(i, 0)
            percentage = (count / len(all_labels) * 100) if all_labels else 0
            print(f"    {i} ({emotion_names[i]}): {count:5d} ({percentage:5.2f}%)")

    return all_valid


def verify_sequence_lengths(data):
    """시퀀스 길이 검증"""
    print("\n" + "="*60)
    print("5. 시퀀스 길이 검증")
    print("="*60)

    for split in ['train', 'dev', 'test']:
        if len(data[split]) == 0:
            continue

        print(f"\n{split} split:")

        all_valid = True
        seq_lengths = []

        for dialog in data[split]:
            # 모든 modality의 길이가 동일한지 확인
            text_len = len(dialog['text'])
            audio_len = len(dialog['audio'])
            visual_len = len(dialog['visual'])
            speaker_len = len(dialog['speakers'])
            label_len = len(dialog['labels'])

            seq_lengths.append(text_len)

            if not (text_len == audio_len == visual_len == speaker_len == label_len):
                print(f"  ❌ 시퀀스 길이 불일치!")
                print(f"     text: {text_len}, audio: {audio_len}, visual: {visual_len}, "
                      f"speakers: {speaker_len}, labels: {label_len}")
                all_valid = False

        if all_valid:
            print(f"  ✓ 모든 대화의 modality 길이 일치")

        # 통계
        print(f"  대화 길이 통계:")
        print(f"    평균: {np.mean(seq_lengths):.2f} 발화")
        print(f"    최소: {np.min(seq_lengths)} 발화")
        print(f"    최대: {np.max(seq_lengths)} 발화")
        print(f"    중앙값: {np.median(seq_lengths):.2f} 발화")

    return all_valid


def verify_speaker_format(data):
    """화자 형식 검증"""
    print("\n" + "="*60)
    print("6. 화자 형식 검증")
    print("="*60)

    for split in ['train', 'dev', 'test']:
        if len(data[split]) == 0:
            continue

        print(f"\n{split} split:")

        all_speakers = set()
        for dialog in data[split]:
            all_speakers.update(dialog['speakers'])

        print(f"  고유 화자: {sorted(all_speakers)}")

        # IEMOCAP의 경우 'M', 'F'만 있어야 함
        expected_speakers = {'M', 'F'}
        if all_speakers.issubset(expected_speakers):
            print(f"  ✓ 유효한 화자 ID")
        else:
            print(f"  ⚠️  예상치 못한 화자 ID: {all_speakers - expected_speakers}")


def print_sample_data(data):
    """샘플 데이터 출력"""
    print("\n" + "="*60)
    print("7. 샘플 데이터")
    print("="*60)

    if len(data['train']) > 0:
        sample = data['train'][0]
        print(f"\nTrain set의 첫 번째 대화:")
        print(f"  발화 수: {len(sample['text'])}")
        print(f"  화자: {sample['speakers']}")
        print(f"  레이블: {sample['labels']}")
        print(f"  텍스트 (일부): {sample['sentence'][:200]}...")

        # 첫 번째 발화의 특징 일부 출력
        if len(sample['text']) > 0:
            print(f"\n  첫 번째 발화의 특징 (처음 5개 값):")
            print(f"    Text:   {sample['text'][0][:5]}")
            print(f"    Audio:  {sample['audio'][0][:5]}")
            print(f"    Visual: {sample['visual'][0][:5]}")


def main():
    parser = argparse.ArgumentParser(description="IEMOCAP 전처리 데이터 검증")
    parser.add_argument(
        "--data_path",
        type=str,
        default="./data/iemocap/data_iemocap.pkl",
        help="전처리된 pickle 파일 경로"
    )
    parser.add_argument(
        "--num_classes",
        type=int,
        default=6,
        choices=[4, 6],
        help="감정 클래스 수"
    )

    args = parser.parse_args()

    # 데이터 로드
    print(f"\n데이터 로드 중: {args.data_path}")
    try:
        with open(args.data_path, 'rb') as f:
            data = pickle.load(f)
        print("✓ 데이터 로드 성공")
    except FileNotFoundError:
        print(f"❌ 파일을 찾을 수 없습니다: {args.data_path}")
        return
    except Exception as e:
        print(f"❌ 데이터 로드 실패: {e}")
        return

    # 검증 실행
    checks = [
        ("데이터 구조", verify_data_structure(data)),
        ("대화 형식", verify_dialog_format(data)),
        ("특징 차원", verify_dimensions(data)),
        ("레이블", verify_labels(data, args.num_classes)),
        ("시퀀스 길이", verify_sequence_lengths(data)),
    ]

    # 추가 정보 출력
    verify_speaker_format(data)
    print_sample_data(data)

    # 최종 요약
    print("\n" + "="*60)
    print("검증 요약")
    print("="*60)

    all_passed = True
    for check_name, passed in checks:
        status = "✓ PASS" if passed else "❌ FAIL"
        print(f"{status}: {check_name}")
        if not passed:
            all_passed = False

    if all_passed:
        print("\n✓✓✓ 모든 검증 통과! 데이터가 올바른 형식입니다. ✓✓✓")
    else:
        print("\n❌❌❌ 일부 검증 실패. 위의 오류를 확인하세요. ❌❌❌")


if __name__ == "__main__":
    main()
