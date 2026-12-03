# FairytaleQA with T5-small

A CPU fine-tuning run for μLearn LLM Practice 4. Given a question and the relevant story passage, T5-small generates an answer. The experiment compares the pretrained model with the fine-tuned model on the same held-out questions.

## Reproduce the experiment

Use Python 3.12 and an internet connection for the initial data and model downloads. Run these commands from the repository root. Installing the PyTorch CPU wheel first avoids downloading GPU dependencies.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python train.py
```

`train.py` prepares the data, fine-tunes the model, and evaluates both checkpoints. It saves the model with the lowest validation loss to `checkpoints/best/`. The dataset cache and checkpoints are generated locally and excluded from version control.

## Dataset and training

The [GEM FairytaleQA release](https://huggingface.co/datasets/GEM/FairytaleQA/tree/b6c76a77359f133f9ee087b65c52a686fada7c15) supplies three story-disjoint splits. The model takes the `question` and `content` fields as input and learns to generate the `answer` field. GEM's `target` and `references` fields contain questions for its question-generation task. The pinned GEM version provides one answer per row.

| Split | Published rows | Published stories | Sampled rows | Sampling seed | Inputs over 256 tokens | Answers over 32 tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 8,548 | 232 | 256 | 42 | 177 | 7 |
| Validation | 1,025 | 23 | 64 | 43 | 39 | 3 |
| Test | 1,007 | 23 | 64 | 44 | 46 | 1 |

The starting checkpoint is [Google's T5-small](https://huggingface.co/google-t5/t5-small/tree/df1b051c49625cf57a3d0d8d3863ed4d13564fe4). Training runs for two epochs with batch size 4, AdamW at a learning rate of 0.0005, weight decay of 0.01, gradient clipping at 1.0, four CPU threads, and training seed 42. Inputs and answer targets are limited to 256 and 32 tokens respectively.

## Results

Both models answered the same 64 held-out questions using greedy decoding with up to 32 new tokens. Normalized exact match checks whether the prediction and reference match after normalization. Token F1 gives partial credit for overlapping tokens.

| Checkpoint | Exact match | Token F1 |
| --- | ---: | ---: |
| Pretrained T5-small | 14.06% (9/64) | 38.76% |
| Fine-tuned T5-small, epoch 1 | 14.06% (9/64) | 38.86% |

Exact match stayed flat, and token F1 increased by 0.10 percentage points on this sample. Scoring uses the full published answer, which can penalize valid paraphrases. The 256-token input limit truncated 46 of the 64 test inputs and can cut off evidence needed to answer a question.

Epoch 1 had the lowest validation negative log-likelihood (NLL), so its checkpoint was used for the test evaluation. Training loss fell further in epoch 2 while validation loss rose.

| Checkpoint | Training NLL | Validation NLL |
| --- | ---: | ---: |
| Pretrained T5-small | — | 2.1561 |
| Epoch 1 | 1.4404 | 1.2092 |
| Epoch 2 | 0.9853 | 1.2741 |

![Training and validation negative log-likelihood by epoch](results/training-loss.png)

The run record includes dataset hashes, sample indices, and settings. The prediction file lists the example IDs and generated answers from both models. [Metrics and run settings](results/metrics.json) · [Predictions](results/predictions.jsonl)

## Credits and license

FairytaleQA was introduced by Ying Xu and colleagues. [FairytaleQA paper (ACL 2022)](https://aclanthology.org/2022.acl-long.34/)

The project code is licensed under Apache 2.0. Google distributes T5-small under Apache 2.0. The FairytaleQA dataset card lists its license as unknown, and the repository excludes the raw dataset. [Project license](LICENSE) · [T5-small model card](https://huggingface.co/google-t5/t5-small) · [FairytaleQA dataset card](https://huggingface.co/datasets/GEM/FairytaleQA)

AI assistance was used to write the scripts, tests, and documentation.
