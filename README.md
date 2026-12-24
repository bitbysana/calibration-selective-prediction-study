# Calibration and Selective Prediction under Distribution Shift: A Reproducibility Study

Guo et al. (2017) found that modern neural networks are too sure of themselves, and that one number, the temperature, fixes most of it. This study repeats that test on CIFAR-10, then blurs the test images and adds noise to see if the fix still holds.

## Features

- ResNet-20 trained with the original CIFAR recipe and the paper's data split
- Error, calibration error and NLL beside the paper's numbers
- Blur and noise at five strengths, with the temperature fitted on clean images only
- A check on whether a rule tuned on clean images still passes the right images to a person
- A temperature dial that moves the reliability chart as you turn it
- A lab where you damage a test picture and watch the confidence

## Results

The paper's claim holds. Temperature scaling cut calibration error (ECE) 4.3 times here and 5.5 times in the paper.

| CIFAR-10 test set              | Paper (ResNet-110) | This study (ResNet-20) |
| ------------------------------ | ------------------ | ---------------------- |
| Test error                     | 6.21%              | 9.90%                  |
| ECE, uncalibrated              | 4.60%              | 4.49%                  |
| ECE, after temperature scaling | 0.83%              | 1.04%                  |
| NLL, uncalibrated              | 0.3285             | 0.3455                 |
| NLL, after temperature scaling | 0.2102             | 0.2932                 |
| Fitted temperature             | Not reported       | 1.643                  |

The fix does not survive a strong shift. It still helps at every strength, but a temperature fitted on clean images leaves the model far too sure of itself on damaged ones.

| Test images       | Accuracy | ECE, uncalibrated | ECE, scaled | Passed to a person |
| ----------------- | -------- | ----------------- | ----------- | ------------------ |
| Clean             | 90.10%   | 4.49%             | 1.04%       | 9.56%              |
| Blur, strength 3  | 70.56%   | 16.21%            | 7.63%       | 25.82%             |
| Blur, strength 5  | 38.74%   | 41.10%            | 29.32%      | 40.46%             |
| Noise, strength 3 | 34.06%   | 49.07%            | 38.22%      | 34.89%             |
| Noise, strength 5 | 24.96%   | 58.15%            | 46.88%      | 34.75%             |

The rule for passing images to a person fails in the same way. It was set to pass on 10% of clean images. Under the strongest noise it passes on 35%, while the model is wrong on 75%.

Every row is in [shift_table.md](outputs/full/results/shift_table.md).

## Stack

Python 3.13, PyTorch, torchvision, Django 6 and plain JavaScript.

## Run

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
python -m pipeline.download_data
python manage.py runserver
```

The trained network and its results are included, so the website works after the download. To repeat the experiment:

```bash
python -m pipeline.train
python -m pipeline.evaluate
python -m pipeline.shift_experiment
```

Training takes about two hours on a laptop CPU and saves after every epoch. Continue a stopped run with `python -m pipeline.train --resume`.

Set `RUN_PROFILE=quick` in `.env` to check the whole pipeline in about a minute. Quick results are kept apart from the real ones.

Run the tests with `python manage.py test`.

## Structure

```text
src/           network, training, corruptions, calibration and risk-coverage
pipeline/      the steps above, one script each
apps/dashboard web pages and the lab API
config/        settings and urls
shared/enums/  methods, shifts, decisions and run profiles
constants.py   every path and setting, and the paper's numbers
```

## Limits

- ResNet-20 replaces the paper's ResNet-110, and it trained for 60 epochs, about a third of the usual recipe.
- The training run was interrupted after epoch 41 and continued from its checkpoint.
- This is one seed, so there are no error bars.
- Blur and noise follow the idea of CIFAR-10-C with their own strengths. The numbers can't be compared with CIFAR-10-C papers.

## References

- Guo et al. (2017). [On Calibration of Modern Neural Networks](https://arxiv.org/abs/1706.04599). ICML.
- He et al. (2016). [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385). CVPR.
- Hendrycks and Dietterich (2019). [Benchmarking Neural Network Robustness to Common Corruptions and Perturbations](https://arxiv.org/abs/1903.12261). ICLR.
- Geifman and El-Yaniv (2017). Selective Classification for Deep Neural Networks. NeurIPS.
- Krizhevsky (2009). [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html).
