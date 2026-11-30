# CIFAR-10_DDPM

CIFAR-10에서 자동차(`automobile`) 클래스만 선택해 직접 구현한 DDPM을 학습했습니다. CPU의 연산 한계에 맞춰 원 논문보다 채널 수와 깊이를 줄인 U-Net을 사용했습니다.

## 사용법

프로젝트 루트에서 PyTorch, TorchVision, Pillow, tqdm이 설치된 가상환경을 활성화한 뒤 실행합니다. 생성과 평가에는 `train.py`에서 저장한 체크포인트가 필요합니다.

| 명령 | 동작 |
| --- | --- |
| `python dataset.py` | 자동차 이미지와 배치의 형태를 확인하고, 미리보기를 `outputs/raw.png`에 저장합니다. |
| `python model.py` | 임의 입력으로 U-Net의 출력 형태를 확인합니다. |
| `python train.py` | DDPM을 학습하고 에폭별 평균 손실을 출력합니다. 가중치는 `checkpoints/ddpm.pt`에 저장합니다. |
| `python generate.py` | 순수 노이즈에서 이미지를 생성해 `outputs/sample.png`에 저장합니다. |
| `python evaluate.py` | 테스트 자동차 이미지 한 장을 여러 노이즈 수준에서 복원합니다. 원본 대비 MSE를 출력하고 비교 이미지를 `outputs/evaluation.png`에 저장합니다. |

## 실험 결과

- **노이즈 제거** — 원본 윤곽이 남아 있는 이미지에서 노이즈를 비교적 잘 제거했습니다.
- **형태 생성의 한계** — 순수 노이즈에서 시작한 샘플은 색과 질감 위주였고, 차체와 바퀴가 일관된 자동차 형태를 이루는 경우는 관찰하기 어려웠습니다.
