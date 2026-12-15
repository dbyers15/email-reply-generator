# GPT-2 Email Reply Generator
**DS6340 Final Project**  
Danny Byers · Sean Murphy · Nick Perrotta

## Overview
Fine-tuning GPT-2 on the AESLC (Annotated Enron Subject Line Corpus) to generate
contextually appropriate email reply drafts. The model adapts its output based on
the tone and register of the received email.

## Interactive Demo
**[Live HuggingFace Space](https://huggingface.co/spaces/dbyers15/email-reply-generator)**

Paste any email into the demo, adjust temperature and reply length, and the model
generates a draft reply in real time.

## Model
Fine-tuned weights hosted on HuggingFace Hub: `dbyers15/gpt2-email-reply`

## Training Results

| Metric | Run 1 (full dataset) | Run 2 (filtered) |
| --- | --- | --- |
| Base model | gpt2 (124M params) | gpt2 (124M params) |
| Dataset | AESLC — 14,436 pairs | AESLC — filtered ~3-5k pairs |
| Filter | None | Removed energy/financial jargon |
| Epochs | 3 | 3 |
| Training time | ~35 min (Colab T4) | ~10 min (Colab T4) |
| Final val loss | 3.20 | 3.46 |

## Project Structure

```
EmailReplyGenerator.ipynb   # Full training notebook
app.py                      # Gradio Space demo
requirements.txt            # Dependencies
README.md
```

## How to Run

```bash
pip install transformers datasets torch accelerate
```

Then open `EmailReplyGenerator.ipynb` in Google Colab with a T4 GPU runtime and run all cells.

## Key Design Choices

- **Model:** GPT-2 (decoder) chosen over BERT (encoder) — generation requires autoregressive decoding, not masked language modeling
- **Input format:** `[email]<|reply|>[reply]<|endoftext|>` per training example
- **Iteration:** Two training runs — the second filtered out Enron financial/energy content to reduce domain noise
- **Inference:** Temperature 0.75 + repetition penalty 1.3 for natural, varied replies

## Limitations

- GPT-2 small (124M params) produces short, sometimes incomplete replies
- AESLC pairs email bodies with subject lines, not true reply text — the model learned subject-line-style completions rather than full reply prose
- Output reflects Enron corporate culture from the early 2000s
- A production system would require fine-tuning on true reply pairs and safety filtering

## References

- Radford et al. (2019). Language Models are Unsupervised Multitask Learners (GPT-2)
- Zhang & Tetreault (2019). Email Subject Line Generation — AESLC dataset
- HuggingFace Transformers Library