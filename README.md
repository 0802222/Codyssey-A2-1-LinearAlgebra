# A2-1-LinearAlgebra

### 신경망이 예측하고, 틀린 정도를 재고, 원인을 거꾸로 찾고, 가중치를 고치는 과정을 수학으로 직접 계산해 보는 과제이다.
- 실제 사진 분류 같은 완성형 모델을 학습시키지는 않는다. 학습 한 번에 들어가는 단계를 하나씩 떼어 작은 예제로 계산한다.
- 계산은 `NumPy`, 그림은 `Matplotlib`과 `Seaborn`만 썼다. 자동으로 미분해 주는 라이브러리는 쓰지 않았다.
- 결과는 그림 15장과 숫자 표로 남겼다. 손으로 계산한 값과 코드로 계산한 값이 허용 오차 안에서 같은지 확인했다.

# 목차

- [빠른 시작](#빠른-시작)
- [1. 인공지능의 이해](#1-인공지능의-이해)
- [2. 이 과제가 뭔가](#2-이-과제가-뭔가)
- [3. 모듈별 설명](#3-모듈별-설명)
    - [3.1 선형대수 모듈 (src/linear_algebra.py)](#31-선형대수-모듈-srclinear_algebra.py)
    - [3.2 미적분 모듈 (src/calculus.py)](#32-미적분-모듈-srccalculus.py)
    - [3.3 역전파 유도 노트북 (notebooks/backprop_derivation.ipynb)](#33-역전파-유도-노트북-notebooksbackprop_derivation.ipynb)
    - [3.4 최적화 모듈 (src/optimizer.py)](#34-최적화-모듈-srcoptimizer.py)
    - [3.5 확률/통계 노트북 (notebooks/probability_loss.ipynb)](#35-확률통계-노트북-notebooksprobability_loss.ipynb)
- [4. 요구사항 체크리스트](#4-요구사항-체크리스트)
- [5. 사용 기술 스택](#5-사용-기술-스택)
- [6. 프로젝트 구조](#6-프로젝트-구조)
- [7. 보너스 과제](#7-보너스-과제)
- [8. 헷갈리기 쉬운 곳](#8-헷갈리기-쉬운-곳)
- [9. 기호 사전](#9-기호-사전)

<br>
<br>

# 빠른 시작

```bash
# 1. 가상환경을 만들고 라이브러리를 설치한다
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 2. 테스트, 모듈, 노트북을 차례로 실행하고 결과를 출력한다 (그림은 outputs/에 저장)
./demo.sh

# 노트북 재실행을 빼고 빠르게 볼 때
./demo.sh --no-nb
```

- 실행하면 단위 테스트 37개가 먼저 돌고, 그다음 모듈과 노트북 결과가 차례로 출력된다.
- 그림은 [outputs/](outputs/) 폴더에 `PNG` 15장으로 저장된다.
- 무작위가 들어가는 곳은 시드 42로 고정해서, 다시 실행해도 같은 숫자가 나온다.

<br>
<br>

# 1. 인공지능의 이해

이 과제를 이해하려면 뉴런에서 시작해 신경망, 머신러닝, 딥러닝, 그리고 이 과제까지 한 줄로 이어서 보면 된다.

| ![뉴런에서 이 과제까지](outputs/intro-v2.png) |
|---|
| 뉴런 → 신경망 → 머신러닝 → 딥러닝 → 이 과제 |

- 뉴런(`Neuron`): 입력에 가중치를 곱해 더하고 활성화 함수를 지나 숫자 하나를 내놓는 계산 단위이다. 생물 뉴런의 수상돌기(받기)와 축삭돌기(보내기)를 흉내 냈다.
- 신경망(`Neural Network`): 뉴런을 층으로 쌓아 앞 층의 출력을 다음 층의 입력으로 넘기는 구조이다. 입력에 행렬을 곱해 예측값을 만드는 앞방향 계산을 순전파라고 한다.
- 머신러닝(`Machine Learning`, 기계 학습): 예제와 정답을 보여 주며 가중치 같은 숫자를 스스로 맞추게 하는 방법이다. 틀린 정도를 손실이라는 숫자 하나로 재고, 줄어드는 방향으로 조금씩 고치는 반복이 학습이다.
- 딥러닝(`Deep Learning`, 심층 학습): 머신러닝 중 층이 깊은 신경망을 쓰는 방법이다. 앞 층은 단순한 특징을, 뒤 층은 그 특징을 조합한 더 큰 특징을 맡는다.
- 이 과제: 딥러닝 학습 한 번의 계산을 단계별로 떼어 직접 해 보는 과제이다. 자동 미분 라이브러리 없이 `NumPy`로 계산해 손계산 값과 대조한다.

<br>
<br>

# 2. 이 과제가 뭔가

신경망 학습은 아래 그림의 네 가지 일을 반복하는 것이다.

라이브러리를 쓰면 이 과정이 한 줄로 끝나지만, 안에서 무슨 일이 일어나는지 모르면 학습이 안 될 때 원인을 찾을 수 없다. 이 과제는 각 단계를 수식으로 풀고 코드로 직접 계산해 그림과 숫자로 확인한다.

| ![신경망 학습 네 단계](outputs/section2-network-v1.png) |
|---|


| 학습 단계 | 필요한 수학 | 이 과제에서 한 것 |
|---|---|---|
| 예측 (순전파) | 선형대수 | 회전, 스케일링, 전단으로 도형이 어떻게 바뀌는지 그림으로 확인 |
| 채점 (손실) | 확률/통계 | 손실 함수가 어떤 확률 가정에서 나오는지 유도 |
| 원인 찾기 (역전파) | 미적분 | 2층 신경망을 손으로 계산하고 코드와 대조 |
| 고치기 (최적화) | 미적분 | 학습률과 `Momentum`이 수렴에 주는 영향을 그림으로 비교 |

<br>
<br>

# 3. 모듈별 설명

과제 요구사항은 결과물을 5개 파일로 나눠 제출 하는 것이다.
- 모듈 3 개 (선형대수, 미적분, 최적화)
- 노트북 2 개 (역전파 유도, 확률/통계)

## 3.1 선형대수 모듈 (`src/linear_algebra.py`)

`선형대수`는 벡터와 행렬로 공간의 변환을 다루는 수학이다. 신경망에서는 입력 데이터에 가중치 행렬을 곱해 다음 층의 값을 만드는 계산이 선형대수에 해당한다.

과제 요구사항: 회전·스케일링·전단 변환 시각화, 행렬식과 면적비 비교, `Power Iteration`으로 최대 고유값 계산, `SVD`(Singular Value Decomposition, 특이값 분해) 이미지 압축·복원 비교를 구현한다.

<br>

| ![matrix-transform](outputs/matrix-transform.png) |
|---|

- **행렬 변환**: 행렬 `A`를 단위 원 위의 각 점의 좌표에 곱하면, 그 점들이 새 위치로 옮겨진다. 모든 점을 같은 행렬로 옮기면 도형 전체가 회전하거나, 가로세로로 늘어나거나, 기울어진다. 이 모듈은 단위 원 위의 점들을 만들고, 변환 전 도형과 변환 후 도형을 한 그림에 겹쳐 그린다.

<br>

| ![transform_rotation](outputs/transform_rotation.png) |
|---|

- **회전**: 회전 행렬을 단위 원의 점들에 곱하면 원이 제자리에서 돌아간다. 모양과 넓이는 그대로이고 위치만 바뀐다.

<br>

| ![transform_scaling](outputs/transform_scaling.png) |
|---|

- **스케일링**: 스케일링 행렬을 단위 원의 점들에 곱하면 가로 방향과 세로 방향이 서로 다른 배율로 늘어나거나 줄어든다. 원은 타원이 된다.

<br>

| ![transform_shear](outputs/transform_shear.png) |
|---|

- **전단**: 전단 행렬을 단위 원의 점들에 곱하면 점들이 한쪽 방향으로 밀려 도형이 기울어진다.

<br>

| ![transform_general](outputs/transform_general.png) |
|---|

- **행렬식**: 행렬식 `det(A)`는 행렬 `A`가 도형의 넓이를 몇 배로 바꾸는지 알려주는 숫자이다. 이 모듈은 변환 전 도형과 변환 후 도형의 넓이를 각각 구해 나눈 면적비를 행렬식과 비교한다. 넓이가 바뀌는 경우도 확인하려고 일반 행렬을 하나 추가했다.

<br>

| ![eigenvector](outputs/eigenvector-v1.png) |
|---|

- **고유값과 고유벡터**: 고유벡터는 행렬을 곱해도 방향이 바뀌지 않고 길이만 바뀌는 특별한 방향의 벡터이고, 그 길이의 배율이 고유값이다. `Power Iteration`은 임의의 벡터에 행렬을 계속 곱해 그 벡터가 최대 고유값의 고유벡터 방향으로 모이게 하는 방법이다. 이 모듈은 매번 벡터의 길이를 1로 맞추며 반복하고, 직접 구한 고유값을 `np.linalg.eig` 결과와 비교해 검증한다.

<br>

| ![svd_compression](outputs/svd_compression.png) |
|---|

- **`SVD` 이미지 압축**: `SVD`는 이미지를 중요한 정보 순서로 쪼개는 방법이다. 앞부분만 남기면 이미지 용량이 줄고, 많이 남길수록 복원한 이미지가 원본 이미지에 가까워진다. 이 모듈은 64x64 흑백 이미지를 분해하고, 남기는 특이값 개수 `k`를 바꿔 복원한 결과를 한 그림에 비교한다.

<br>

확인할 곳
- 코드: [src/linear_algebra.py](src/linear_algebra.py)

<br>

## 3.2 미적분 모듈 (`src/calculus.py`)

`미적분`은 함수가 얼마나 가파르게 변하는지를 재는 수학이다. 신경망에서는 가중치를 조금 바꾸면 손실이 얼마나 바뀌는지를 미분으로 구해, 가중치를 어느 방향으로 고칠지 정한다.

과제 요구사항: 중심차분 수치 미분과 등고선 위 기울기 화살표 그림을 구현한다.

| ![numerical-derivative](outputs/numerical-derivative-v1.png) |
|---|

- **수치 미분**: 미분은 지금 위치에서 함수가 얼마나 가파른지 재는 것이다. 중심차분법은 어떤 점의 양쪽에서 함수값을 구해 그 차이로 기울기를 근사하는 방법이다. 이 모듈은 중심차분법으로 수치 미분을 계산하고, 손으로 푼 미분값과 비교한다.

<br>

| ![gradient_bowl](outputs/gradient_bowl.png) |
|---|

- **기울기 벡터**: 변수가 두 개면 방향마다 기울기가 다르다. 방향별 기울기를 모은 것이 `Gradient`(기울기 벡터)이고, 기울기 벡터는 함수가 가장 가파르게 올라가는 방향을 가리킨다. 이 모듈은 등고선 위의 여러 점에서 기울기 방향을 화살표로 그린다.

<br>

| ![contour](outputs/contour-v1.png) |
|---|

- **등고선**: 등고선은 높이가 같은 점들을 이은 선이다. 기울기 화살표는 등고선과 항상 수직이다. 등고선을 따라 움직이면 높이가 바뀌지 않기 때문이다. 이 모듈은 화살표와 등고선이 수직인지 그림으로 확인한다.

<br>

| ![gradient_elliptic](outputs/gradient_elliptic.png) |
|---|

- **길쭉한 함수**: 방향마다 가파른 정도가 크게 다른 함수에서는 기울기 화살표가 원점을 곧바로 향하지 않는다. 이 모듈은 길쭉한 함수에서도 같은 방법으로 등고선과 화살표를 그려 그 차이를 보여준다.

<br>

확인할 곳
- 코드: [src/calculus.py](src/calculus.py)

<br>

## 3.3 역전파 유도 노트북 (`notebooks/backprop_derivation.ipynb`)

`역전파`는 예측이 정답과 달라서 생긴 손실을 출력층에서 입력층 방향으로 거꾸로 나누어, 각 가중치가 손실을 얼마나 키웠는지 계산하는 방법이다. 신경망이 틀린 원인을 찾아 가중치를 고칠 수 있는 이유가 이 계산 덕분이다.

과제 요구사항: 2층 신경망의 순전파·역전파 수식을 유도하고, 고정 예제를 손계산해 중간 체크포인트와 모양(shape)을 기록하고, `NumPy` 코드 결과와 소수점 4자리까지 맞춘다.

| ![forward-propagation](outputs/forward-propagation-v1.png) |
|---|

- **순전파**: 입력이 신경망에 들어가서 예측이 나오는 방향의 계산이 순전파이다. 중간값 `z`는 입력에 가중치를 곱해 더한 가중합에 편향을 더한 값이고, `z`에 활성화 함수를 적용한 값이 `a`이다. 이 노트북은 입력 2개, 은닉 2개, 출력 1개인 신경망의 순전파 수식을 단계별로 적는다.

<br>

| ![backpropagation](outputs/backpropagation-v1.png) |
|---|

- **역전파와 연쇄 법칙**: 손실부터 거꾸로 내려오며 각 가중치가 손실을 얼마나 키웠는지 계산하는 방향의 계산이 역전파이다. 연쇄 법칙은 사슬처럼 이어진 계산의 미분을 각 고리의 미분을 곱해서 구하는 규칙이다. 이 노트북은 출력층에서 입력층 방향으로 연쇄 법칙을 적용해 필요한 미분을 하나씩 유도한다.

<br>

| ![hand-calculation](outputs/hand-calculation-v1.png) |
|---|

- **손계산과 코드 검증**: 이 노트북은 과제에서 정해 준 고정 예제를 손으로 계산해 중간값을 기록하고, 같은 계산을 `NumPy` 코드로 수행해 두 결과가 소수점 4자리까지 같은지 확인한다. 계산 코드는 `src/backprop.py`에 따로 두고 노트북이 그 코드를 불러 검증한다.

<br>


손계산 체크포인트

| 값 | 모양 | 계산 | 결과 |
|---|---|---|---|
| `z1` | (2,) | `W1 @ x + b1` | [0.1000, 0.3000] |
| `a1` | (2,) | `z1`에 활성화 함수 적용 | [0.5250, 0.5744] |
| `z2` | 숫자 하나 | `W2 · a1 + b2` | 0.6072 |
| 예측 `ŷ` | 숫자 하나 | `z2`에 활성화 함수 적용 | 0.6473 |
| `∂L/∂z2` | 숫자 하나 | 예측 - 정답 | -0.3527 |
| `∂L/∂W1` | (2, 2) | 거꾸로 곱해 계산 | [[-0.0440, 0], [-0.0517, 0]] |

확인할 곳
- 노트북: [notebooks/backprop_derivation.ipynb](notebooks/backprop_derivation.ipynb)
- 코드: [src/backprop.py](src/backprop.py)

<br>

## 3.4 최적화 모듈 (`src/optimizer.py`)

`최적화(optimizer)`는 함숫값이 가장 작아지는 지점을 찾아가는 수학이다. 신경망에서는 손실이 가장 작아지도록 가중치를 조금씩 움직이는 일이 최적화에 해당한다.

과제 요구사항: `Vanilla GD`(Gradient Descent, 경사하강법)와 `Momentum` 옵티마이저를 구현하고, 수렴 경로와 학습률 발산을 비교한다.

| ![gd_path](outputs/gd_path.png) |
|---|

- **경사하강법**: 경사하강법은 기울기의 반대 방향으로 조금씩 움직여 함숫값이 가장 작은 곳을 찾아가는 방법이다. 한 걸음의 크기를 정하는 숫자가 학습률이다. 이 모듈은 경사하강법을 클래스로 구현하고, 움직인 경로를 등고선 위에 그린다.

<br>

| ![gd_divergence](outputs/gd_divergence.png) |
|---|

- **학습률과 발산**: 학습률이 너무 크면 움직이는 점이 목표를 지나쳐 반대쪽으로 멀어지고, 이 일이 반복되면 점이 점점 멀어지는 발산이 일어난다. 이 모듈은 학습률을 바꿔 가며 경로가 수렴하는지 발산하는지 그래프로 비교한다.

<br>

| ![momentum_vs_gd_bowl](outputs/momentum_vs_gd_bowl.png) |
|---|

- **`Momentum`**: `Momentum`은 지난 걸음의 방향을 기억해 다음 걸음에 더하는 방법이다. 같은 방향으로 계속 움직이면 속도가 붙고, 방향이 번갈아 바뀌면 서로 상쇄된다. 이 모듈은 `Momentum`을 클래스로 구현하고, 두 방법의 경로를 한 그림에 겹쳐 비교한다.

<br>

| ![momentum_vs_gd_elliptic](outputs/momentum_vs_gd_elliptic.png) |
|---|

- **길쭉한 함수에서의 비교**: 방향마다 가파른 정도가 크게 다른 함수에서는 경사하강법이 지그재그로 움직이기 쉽다. 이 모듈은 길쭉한 함수에서도 두 방법의 경로를 겹쳐 그려 `Momentum`의 이점을 확인한다.

<br>

확인할 곳
- 코드: [src/optimizer.py](src/optimizer.py)

<br>

## 3.5 확률/통계 노트북 (`notebooks/probability_loss.ipynb`)

`확률과 통계`는 불확실한 사건이 일어날 가능성을 숫자로 다루는 수학이다. 신경망에서는 예측을 확률로 바꾸고, 그 확률이 정답과 얼마나 맞는지를 손실 함수로 재는 데 쓴다.

과제 요구사항: 정규분포와 베르누이 분포 그림, 소프트맥스 구현, 손실 함수와 `MLE`(Maximum Likelihood Estimation, 최대우도추정)의 연결 유도를 구현한다.

| ![normal_pdf](outputs/normal_pdf.png) |
|---|

- **정규분포**: 정규분포는 평균을 중심으로 종 모양으로 퍼지는 연속값의 분포이다. 이 노트북은 평균과 퍼짐이 다른 정규분포 두 개의 곡선을 한 그림에 비교한다.

<br>

| ![bernoulli_pmf](outputs/bernoulli_pmf.png) |
|---|

- **베르누이 분포**: 베르누이 분포는 결과가 0 아니면 1인 사건의 분포이다. 이 노트북은 1이 나올 확률이 다른 베르누이 분포 두 개를 막대그래프로 비교한다.

<br>

| ![softmax](outputs/softmax-v1.png) |
|---|

- **소프트맥스**: 소프트맥스는 숫자 여러 개를 합이 1인 확률로 바꾸는 함수이다. 이 노트북은 소프트맥스를 구현하고, 출력의 합이 1과 얼마나 차이 나는지 확인한다.

<br>

| ![mse_vs_gaussian_nll](outputs/mse_vs_gaussian_nll.png) |
|---|

- **`MSE`와 `MLE`**: `MSE`(Mean Squared Error, 평균 제곱 오차)는 예측과 정답의 차이를 제곱해 평균 낸 손실이다. 정답이 정규분포를 따른다고 가정하면, `MSE`를 줄이는 일이 관측한 데이터가 나올 확률을 가장 크게 만드는 `MLE`와 같아진다. 이 노트북은 그 연결을 수식으로 유도하고 그림으로 확인한다.

<br>

| ![cross-entropy-mle](outputs/cross-entropy-mle-v1.png) |
|---|

- **교차 엔트로피와 `MLE`**: 교차 엔트로피는 정답이 0 아니면 1인 문제에서 쓰는 손실이다. 정답이 베르누이 분포를 따른다고 가정하면, 교차 엔트로피를 줄이는 일이 `MLE`와 같아진다. 이 노트북은 그 연결도 수식으로 유도한다. 계산 코드는 `src/probability.py`에 따로 두고 노트북이 그 코드를 불러 검증한다.

<br>


확인할 곳
- 노트북: [notebooks/probability_loss.ipynb](notebooks/probability_loss.ipynb)
- 코드: [src/probability.py](src/probability.py)

<br>
<br>

# 4. 요구사항 체크리스트

앞에서 설명한 모듈과 노트북이 과제 요구사항을 어떻게 만족하는지 한 표로 정리했다. 평가자는 이 표로 대조하면 된다.

| 영역 | 요구사항 | 결과 | 확인할 곳 |
|---|---|---|---|
| 선형대수 | 회전, 스케일링, 전단을 변환 전후 겹쳐 출력 | 3종 + 일반 행렬 1종 | [outputs/transform_*.png](outputs/) |
| 선형대수 | 행렬식과 면적비 오차 1% 이내 | 4종 모두 0.000000% | [3.1](#31-선형대수-모듈-srclinear_algebra.py) |
| 선형대수 | `Power Iteration`으로 최대 고유값 계산 | 4.6180, 21회에 수렴 | `src/linear_algebra.py`의 `power_iteration()` |
| 선형대수 | `np.linalg.eig`와 오차 5% 이내 | 0.000000% | [3.1](#31-선형대수-모듈-srclinear_algebra.py) |
| 선형대수 | `SVD`(Singular Value Decomposition, 특이값 분해) `k = 10, 50, 100` 복원을 한 그림에 비교 | 오차 16.97%, 0.62%, 0% | [outputs/svd_compression.png](outputs/svd_compression.png) |
| 미적분 | `f(x)=x²`, `x=3` 수치 미분 오차 1e-4 이내 | 오차 3.93e-11 | `src/calculus.py`의 `central_difference()` |
| 미적분 | `x²+y²` 등고선과 기울기 화살표 | 반지름 3개 × 점 12개 | [outputs/gradient_bowl.png](outputs/gradient_bowl.png) |
| 미적분 | 화살표가 등고선에 수직인지 확인 | 각도 90.0000도 | [3.2](#32-미적분-모듈-srccalculus.py) |
| 역전파 | 순전파 수식과 역전파 단계별 유도 | 미분 6개 모두 유도 | [notebooks/backprop_derivation.ipynb](notebooks/backprop_derivation.ipynb) 2, 3장 |
| 역전파 | 고정 예제 손계산과 중간값 기록 | `z1, a1, z2, y_pred` 기록 | 역전파 노트북 4장 |
| 역전파 | 단계마다 모양(shape) 표기 | 모든 값에 표기 | 역전파 노트북 1, 4, 5장 |
| 역전파 | 코드 결과와 소수점 4자리 일치 | 10개 항목 모두 일치 | [3.3](#33-역전파-유도-노트북-notebooksbackprop_derivation.ipynb) |
| 최적화 | `Vanilla GD`(Gradient Descent, 경사하강법) 학습률 0.1, 100회 뒤 반경 0.1 이내 | 원점 거리 1.44e-09 | [outputs/gd_path.png](outputs/gd_path.png) |
| 최적화 | 학습률이 크면 발산하는 그래프 | 함수별로 발산 지점 확인 | [outputs/gd_divergence.png](outputs/gd_divergence.png) |
| 최적화 | `Momentum`(β=0.9) 구현과 `GD` 비교 | 학습률 0.01에서 거리 0.030 대 0.938 | `src/optimizer.py`의 `Momentum` 클래스 |
| 최적화 | 두 방법의 경로를 한 그림에 겹쳐 출력 | 함수별 그림 2장 | [outputs/momentum_vs_gd_bowl.png](outputs/momentum_vs_gd_bowl.png) |
| 최적화 | 길쭉한 함수에서 `Momentum`의 이점 확인 | `GD`가 못 가는 학습률에서도 수렴 | [outputs/momentum_vs_gd_elliptic.png](outputs/momentum_vs_gd_elliptic.png) |
| 확률/통계 | 정규분포 곡선 2종, 베르누이 막대 2종 비교 | 각각 한 그림에 출력 | [outputs/normal_pdf.png](outputs/normal_pdf.png), [outputs/bernoulli_pmf.png](outputs/bernoulli_pmf.png) |
| 확률/통계 | 소프트맥스 출력 합과 1의 차이 1e-6 이내 | 최대 1.1e-16 | [notebooks/probability_loss.ipynb](notebooks/probability_loss.ipynb) 2장 |
| 확률/통계 | `MSE`(Mean Squared Error, 평균 제곱 오차)가 정규분포 가정에서 나오는지 유도 | 수식과 숫자 확인 | 확률 노트북 3장 |
| 확률/통계 | 교차 엔트로피가 베르누이 가정에서 나오는지 유도 | 수식과 숫자 확인 | 확률 노트북 4장 |
| 공통 | 시드 고정, 그림을 `outputs/`에 저장 | 시드 42, 그림 15장 | `src/constants.py` |
| 공통 | 함수마다 설명(Docstring)과 수식 명시 | 검사 도구 통과 | 각 모듈 파일 |
| 공통 | `requirements.txt`에 라이브러리와 버전 명시 | `NumPy` 1.21 이상, `Matplotlib` 3.4 이상 | [requirements.txt](requirements.txt) |

<br>
<br>

# 5. 사용 기술 스택

| 분류 | 기술 | 설명 |
|---|---|---|
| 언어 | `Python 3.11` (3.8에서도 동작 확인) | 읽기 쉬운 문법으로 수치 계산과 데이터 처리에 널리 쓰는 프로그래밍 언어 |
| 수학 계산 | `NumPy` | 행렬식 계산, 특이값 분해, 고유값 계산 등 배열 기반 수치 계산 라이브러리 |
| 시각화 | `Matplotlib` | 선 그래프, 등고선, 이미지 등 정적 그림을 그리는 시각화 라이브러리 |
| 시각화 | `Seaborn` | `Matplotlib` 위에 통계 그래프를 쉽게 그리는 시각화 라이브러리 |
| 실행 환경 | `Jupyter`, `nbconvert` | 코드와 설명을 셀 단위로 실행하고 결과를 문서로 남기는 노트북 환경과 변환 도구 |

- 자동으로 미분해 주는 라이브러리와 `scikit-learn`은 쓰지 않았다.
- `np.linalg.eig`는 고유값 계산 자체가 아니라, 직접 계산한 결과를 검증하는 곳에서만 썼다.

<br>
<br>

# 6. 프로젝트 구조

```
Codyssey-A2-1-LinearAlgebra/
├── data/
│   ├── prepare_image.py         # 공개 사진을 64x64 흑백으로 줄이는 스크립트
│   └── sample_image_64.png      # SVD 압축에 쓰는 이미지
├── src/
│   ├── constants.py             # 공통 상수 (시드 42, outputs/ 경로)
│   ├── linear_algebra.py        # 행렬 변환, Power Iteration, SVD
│   ├── calculus.py              # 수치 미분, 기울기, 테스트 함수
│   ├── backprop.py              # 2층 신경망 순전파와 역전파
│   ├── optimizer.py             # 경사하강법과 Momentum 등
│   └── probability.py           # 분포, 소프트맥스, 손실 함수
├── notebooks/
│   ├── backprop_derivation.ipynb    # 역전파 유도와 손계산
│   └── probability_loss.ipynb       # 확률 분포와 손실 함수 유도
├── outputs/                     # 시각화 그림 15장
├── docs/
│   └── run_guide.md             # 단계별 실행 안내
├── tests/                       # 단위 테스트 37개
├── README.md
├── study.md                     # 개념 사전
├── requirements.txt             # 실행용 라이브러리
└── demo.sh                      # 시연 스크립트
```

- 데이터는 외부 데이터셋 없이 수식으로 만든 점과 함수를 썼다. 이미지만 공개 사진 한 장을 64x64 흑백으로 줄여 썼다.
- 개념 정의가 더 필요하면 [study.md](study.md)를 본다.

<br>
<br>

# 7. 보너스 과제

| 보너스 | 구현 위치 | 결과 |
|---|---|---|
| `Adam`(Adaptive Moment Estimation, 적응적 모멘트 추정) 옵티마이저 | `src/optimizer.py`의 `Adam` 클래스 | 길쭉한 함수에서 반경 0.001까지 162번. 좌표마다 걸음 크기를 맞춰 준다 |
| `Newton Method` | `src/optimizer.py`의 `NewtonMethod` 클래스 | 2차 함수라 1번 만에 원점. 대신 곡률 행렬을 구하고 풀어야 한다 |
| 정보 이론 | `src/probability.py`, 확률 노트북 6장 | 엔트로피와 `KL`(Kullback-Leibler, 쿨백-라이블러) 발산의 관계식을 숫자로 확인 |

결과 그림

| ![bonus_optimizers](outputs/bonus_optimizers.png) |
|---|
| `optimizer.py` - 보너스 옵티마이저 비교 |

<br>
<br>

# 8. 기호 사전

| 기호 | 읽는 법 | 어원 | 뜻 |
|---|---|---|---|
| `x` | 엑스 | 관례 | 입력 |
| `W` | 더블유 | `Weight`(웨이트) | 가중치. 입력에 곱하는 숫자들 |
| `b` | 비 | `bias`(바이어스) | 편향. 가중합에 더하는 숫자 |
| `z` | 제트 | 관례 | 가중합에 편향을 더한 값. 활성화 함수를 지나기 전 단계 |
| `a` | 에이 | `activation`(액티베이션) | `z`에 활성화 함수를 적용한 값 |
| `ŷ` | 와이 햇 | `y` + `hat`(햇) | 예측값 |
| `y` | 와이 | 관례 | 정답 |
| `L` | 엘 | `Loss`(로스) | 손실. 얼마나 틀렸는지 나타내는 숫자 |
| `∂L/∂W` | 엘을 더블유로 편미분 | `partial`(파셜) | 가중치 `W`를 조금 바꾸면 손실이 얼마나 바뀌는지 |
| `η` | 에타 | `eta`(에타) | 학습률. 한 걸음의 크기 |
| `β` | 베타 | `beta`(베타) | `Momentum`에서 지난 걸음을 얼마나 기억할지 정하는 숫자 |
| `λ` | 람다 | `lambda`(람다) | 고유값. 고유벡터 방향으로 길이가 몇 배가 되는지 |
| `σ` | 시그마 | `sigma`(시그마) | 활성화 함수 이름으로 쓰일 때는 시그모이드, 분포에서는 표준편차 |
| `∇f` | 그래디언트 에프 | `nabla`(나블라) | 함수 `f`의 기울기 벡터 |
| `det(A)` | 디터미넌트 에이 | `determinant`(디터미넌트) | 행렬식. 넓이가 몇 배가 되는지 |
| 모양(shape) | 셰이프 | `shape`(셰이프) | 배열의 크기. 예: (2, 2)는 2행 2열 |
| `′` | 프라임 | `prime`(프라임) | 미분했다는 표시. 예: `f′(x)`는 `f`를 `x`로 미분한 값이다 |
| `@` | 앳 | `at`(앳) | 행렬 곱셈 기호. `W1 @ x`는 행렬 `W1`과 벡터 `x`를 곱한다는 뜻이다 |
