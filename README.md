# GPT-2 Email Reply Generator
**Final Project — Transformers Course**
Danny Byers · Sean [Last] · Nick [Last]

## Video Presentation
📹 [Watch the recorded presentation](#) ← add Zoom link here before submitting

## Interactive Demo
🤖 **[Live HuggingFace Space](https://huggingface.co/spaces/dbyers15/email-reply-generator)** — paste any email and the model generates a reply draft in real time.

To run the demo locally if the hosted Space is unavailable:
```
pip install transformers torch gradio spaces
python app.py
```

---

## Purpose
Can a transformer model learn to generate appropriate email replies — adapting tone, formality, and length — purely from real email data, without explicit rules? We explore this using GPT-2 (a decoder-only transformer) fine-tuned on the Enron email corpus, investigating how fine-tuning and inference parameter choices affect output quality.

**Why GPT-2 over BERT?** BERT is an encoder designed for understanding text. GPT-2 is a decoder designed for generating it — autoregressive decoding is required for open-ended reply generation.

**Related work:**
- Radford et al. (2019). Language Models are Unsupervised Multitask Learners (GPT-2). OpenAI.
- Zhang & Tetreault (2019). This Email Could Save Your Life: Introducing the Task of Email Subject Line Generation. ACL. (AESLC dataset)
- Devlin et al. (2018). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. (context for encoder vs. decoder choice)

---

## Methods
We compare four experimental conditions using the same base model (GPT-2 small, 124M parameters) and the same three test prompts.

**Input format:** `[received email]<|reply|>[reply]<|endoftext|>`
During training, loss is computed on the reply tokens. At inference, we feed a received email and let the model generate a completion after the separator.

| Condition | Description | Dataset | Key inference params |
| --- | --- | --- | --- |
| 1 | Base GPT-2, no fine-tuning (baseline) | None | temp=0.75 |
| 2 | GPT-2 fine-tuned on full AESLC | 14,436 pairs, unfiltered | temp=0.8 |
| 3 | GPT-2 + full AESLC + inference tuning | 14,436 pairs, unfiltered | temp=0.8, rep_penalty=1.3 |
| 4 | GPT-2 + filtered AESLC + inference tuning | ~3-5k pairs, jargon filtered | temp=0.75, rep_penalty=1.3 |

**Dataset:** Yale-LILY/aeslc — real Enron employee emails paired with subject lines used as reply targets. Condition 4 applies a jargon filter removing emails containing energy/financial domain terms (FERC, MMBTU, megawatt, etc.) to reduce domain-specific noise.

**Connection to course:** This project applies the pre-training + fine-tuning paradigm central to the transformer curriculum, using a decoder-only architecture (GPT-2) and the HuggingFace Trainer API for adaptation.

---

## Evaluation
**Quantitative:** Validation loss and perplexity tracked across training epochs for Conditions 2 and 4.

| Condition | Final val loss | Perplexity (e^loss) | Training time |
| --- | --- | --- | --- |
| 1 (baseline) | n/a | n/a | n/a |
| 2 (full AESLC) | 3.20 | 24.5 | ~35 min (Colab T4) |
| 3 (inference tuned) | 3.20 | 24.5 | same model as C2 |
| 4 (filtered + tuned) | 3.46 | 31.9 | ~10 min (Colab T4) |

![Training vs Validation Loss](loss_curves.png)

**Qualitative:** We evaluate all 4 conditions on the same three prompts covering different formality registers:
- Casual: *"Hey, are you free for lunch tomorrow? Let me know!"*
- Follow-up: *"Hi, just wanted to follow up on the report from last week. Any update?"*
- Formal: *"Dear Mr. Johnson, I am writing to inquire about the status of our contract renewal."*

---

## Results

### Sample outputs across conditions

| Email | C1 (baseline) | C2 (full AESLC) | C3 (+rep penalty) | C4 (filtered+tuned) |
| --- | --- | --- | --- | --- |
| "Hey, are you free for lunch tomorrow?" | Generic text continuation | "Happy Thanksgiving -- and Happy New Year!!!" | Similar Enron-flavored output | "Happy Thanksgiving -- and Happy New Year!!!" |
| "Hi, just wanted to follow up on the report..." | Generic text continuation | Enron financial content | Shorter, less rambling | "New York City" |
| "Dear Mr. Johnson...contract renewal." | Generic text continuation | "Loan Agreement -- FERC Refund" | Less jargon | "Revised Contracts" |

All fine-tuned conditions (2-4) produced more email-like outputs than the untuned baseline (Condition 1). The dataset filter in Condition 4 reduced Enron-specific financial rambling. However, all fine-tuned conditions generated subject-line-style completions rather than full reply prose — a limitation of the AESLC dataset discussed below.

---

## Discussion
The outputs reflect a known limitation of AESLC: it was designed for subject line generation, not reply generation. The model learned the statistical patterns of Enron email subject lines rather than reply prose. This is an artifact of dataset choice, not model capacity — training loss decreased consistently across all epochs (see loss curves above), confirming the model did learn from the data.

The comparison between Conditions 3 and 4 isolates the effect of data filtering: removing domain-specific noise improved output coherence even with a significantly smaller training set (~3-5k vs 14k examples). This suggests data quality matters more than quantity for this task.

Conditions 2 and 3 share the same trained weights and differ only in inference parameters — the improvement from C2 to C3 demonstrates that inference tuning (repetition penalty) can meaningfully affect output quality without any retraining.

What the results do not establish: whether a GPT-2-based system could produce production-quality replies with better data, or how outputs would generalize to email domains outside the Enron corpus.

---

## Conclusions and Limitations
**Limitations:**
- GPT-2 small (124M params) is too small for fluent generation by modern standards
- AESLC pairs emails with subject lines, not actual replies — a true (email, reply) pair dataset would be required for this task
- Output reflects early-2000s Enron corporate culture; tone adaptation to individual users would require personal email fine-tuning
- No safety filtering — a production system would need content moderation before sending generated replies

**Next steps:** Larger model (GPT-2 medium/large or a modern small LLM), a true (email, reply) pair dataset, RLHF or DPO for alignment, and safety filtering.

**Connection to course:** This project demonstrates the core transformer paradigm: pre-train once on massive data to build general language understanding, then fine-tune on a small task-specific dataset to specialize. The comparison across four conditions shows how training data quality, dataset filtering, and inference parameters each independently affect outputs — the same levers discussed throughout the course.

---

## Team Contributions
| Member | Contribution |
| --- | --- |
| Danny | Project setup, training pipeline (Conditions 2 & 4), GitHub repo, dataset filtering strategy |
| Sean | HuggingFace Space demo (app.py), Condition 3 inference tuning, requirements |
| Nick | Condition 1 baseline, presentation demo segment, results analysis and discussion |

---

## Project Structure
```
EmailReplyGenerator.ipynb   # Full training notebook — all 4 conditions
app.py                      # Gradio Space demo (deployed on HuggingFace Spaces)
requirements.txt            # Python dependencies
loss_curves.png             # Training vs validation loss plot (Conditions 2 & 4)
README.md
```

## Setup and Execution
```
pip install transformers datasets torch accelerate
```
Open `EmailReplyGenerator.ipynb` in Google Colab, select a T4 GPU runtime (Runtime → Change runtime type → T4 GPU), and run all cells in order. Cells are labeled by condition.

To run only inference without retraining, load the hosted model directly:
```python
from transformers import pipeline
clf = pipeline("text-generation", model="dbyers15/gpt2-email-reply")
```

## Model and Data Sources
- **Base model:** `gpt2` — OpenAI GPT-2 small (124M parameters) via HuggingFace
- **Fine-tuned model:** `dbyers15/gpt2-email-reply` on HuggingFace Hub
- **Dataset:** `Yale-LILY/aeslc` — Annotated Enron Subject Line Corpus

## Licenses and Citations
- GPT-2: MIT License (OpenAI)
- AESLC dataset: No known license (academic use)
- HuggingFace Transformers: Apache 2.0

**Citations:**
```
Radford et al. (2019). Language Models are Unsupervised Multitask Learners. OpenAI Blog.

Zhang, R. & Tetreault, J. (2019). This Email Could Save Your Life: Introducing the Task
of Email Subject Line Generation. ACL 2019.

Wolf et al. (2020). HuggingFace's Transformers: State-of-the-art Natural Language Processing.
EMNLP 2020.
```
