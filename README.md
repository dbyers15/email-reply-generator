# GPT-2 Email Generator: What Does Fine-Tuning on Enron Email Teach?
**Final Project, DS 6340: Generative AI in Theory and Practice, Vanderbilt University**
Danny Byers · Sean Murphy · Nick Perrotta

| | |
| --- | --- |
| 📹 **Video** | [Watch the presentation (14:36)](https://vanderbilt.box.com/s/q42pzudv184gvl51dcy6nwhmrf15pwwo) |
| 🤖 **Live demo** | [HuggingFace Space](https://huggingface.co/spaces/dbyers15/email-reply-generator) (if it is down, see [Run the demo locally](#run-the-demo-locally)) |
| 📊 **Slides** | [`GPT-2 Email Reply Generator.pdf`](GPT-2%20Email%20Reply%20Generator.pdf) |
| 📓 **Code** | [`EmailReplyGenerator.ipynb`](EmailReplyGenerator.ipynb) (C1 to C4), [`Condition5_RealReplies.ipynb`](Condition5_RealReplies.ipynb) (C5) |
| 📄 **All outputs** | [C1 to C4](results/sample_outputs.md), [C5](results/condition5/samples.md) |

**Summary:** We set out to build an email reply generator with GPT-2 small. We compared four conditions that vary fine-tuning, decoding, and training data. Fine-tuning moved the model from web text to workplace email, but the outputs drift toward subject lines instead of replies. That is what the training data asked for: our first dataset pairs each email with its subject line. In a follow-up (Condition 5), we trained the same model on real Enron replies. Perplexity on held-out replies fell from 57.3 for plain GPT-2 to 28.5, and the outputs read like replies.

**Contents:** [Purpose](#purpose) · [Methods](#methods) · [Evaluation](#evaluation) · [Results](#results) · [Discussion](#discussion) · [Limitations and Conclusions](#limitations-and-conclusions) · [Setup](#setup-and-execution) · [Contributions](#team-contributions) · [Sources and Licenses](#sources-and-licenses)

---

## Purpose
**Question:** How do fine-tuning, decoding settings, and training data filtering change what GPT-2 writes when it is given an email?

Email is a useful test case because the task is narrow and a bad output is easy to spot. We are not claiming to have a production tool.

**Background**
- **GPT-2** (Radford et al., 2019) is a decoder-only transformer pre-trained on about 40 GB of web text. We chose a decoder because it generates text left to right. BERT (Devlin et al., 2019) is an encoder and is better suited to understanding text than writing it.
- **Smart Reply** (Kannan et al., 2016) and **Smart Compose** (Chen et al., 2019) are Google systems that suggest and complete email text. Both were trained on large private email collections.
- **AESLC** (Zhang & Tetreault, 2019) is a public dataset of Enron emails paired with subject lines. It was built for subject line generation.

**Connection to the course:** causal self-attention, transfer learning, fine-tuning, decoding strategies, and evaluation of generative models.

---

## Methods
All conditions use GPT-2 small (124M parameters).

| | C1: Baseline | C2: Fine-tuned | C3: + Penalty | C4: Filtered + Penalty |
| --- | --- | --- | --- | --- |
| Weights | Pre-trained GPT-2 | Fine-tuned on full AESLC | Same as C2 | Fine-tuned on filtered AESLC |
| Training emails | None | 14,436 | 14,436 | 4,888 |
| Validation emails | None | 1,960 | 1,960 | 644 |
| Repetition penalty | None | None | 1.3 | 1.3 |
| Temperature | 0.75 | 0.8 | 0.8 | 0.75 |
| Max input tokens (training) | n/a | 512 | 512 | 256 |
| Max new tokens | 80 | 100 | 60 | 80 |
| Training time (Colab T4) | None | ~46 min | None | ~9 min |

**Why these four:** C1 to C2 shows the effect of fine-tuning. C2 to C3 shows the effect of decoding, since the weights are identical. C3 to C4 mostly shows the effect of the training data, although some settings also differ (see [Limitations](#limitations-and-conclusions)).

**Data format:** `[email body]<|reply|>[subject line]<|endoftext|>`. AESLC has no replies, so the subject line is the target.

**Filter (C4):** keep emails with 100 to 400 characters and subject lines over 10 characters. Drop emails containing `ferc`, `enron`, `mmbtu`, `kwh`, `megawatt`, `refund`, or `invoice`. The goal was shorter, more conversational text with less industry jargon.

**Training:** HuggingFace Trainer, 3 epochs, learning rate 5e-5 with linear warmup and decay, weight decay 0.01, effective batch size 16. The loss covers the whole sequence, meaning the email and the subject line, with only padding masked.

---

### Follow-up: Condition 5, real replies
C1 to C4 led us to a claim: the model writes subject lines because subject lines were its target. Condition 5 tests that claim by changing the target. We ran it after recording the main presentation.

| | C5a | C5b |
| --- | --- | --- |
| Training target | Real reply | Real reply |
| Loss covers | Email and reply (same as C2) | Reply only |
| Train / validation / test pairs | 9,539 / 1,103 / 1,091 | Same |
| Training time (Colab T4) | 8.6 min | 8.5 min |

**Data:** the Enron Email-Reply Dataset (EER-2025) has 15,377 email and reply pairs. We kept emails of 5 to 200 words and replies of 3 to 100 words, and removed duplicates and replies that quote the whole email. That left 11,733 pairs. We split by conversation, so no thread appears in more than one split.

**Training:** pre-trained GPT-2 small with the same epochs, learning rate, batch size, and 512-token limit as C2.

---

## Evaluation
**Quantitative:** validation loss and perplexity after each epoch for the two training runs. We use these to check that training worked and to look for overfitting. C2 and C4 were scored on different validation sets, so their losses **cannot be used to rank them**. C1 was not scored.

**Qualitative:** all four conditions receive the same three prompts: a report follow-up, a formal contract question, and a casual lunch invite. We ask three questions about each output:
1. **Format:** does it look like email?
2. **Relevance:** does it relate to the prompt?
3. **Repetition:** does it loop?

This is our own judgment on one sampled output per prompt. We treat it as suggestive evidence.

**Condition 5 evaluation:** C1, C4, C5a, and C5b are scored on the same 1,091 held-out replies, with loss on the reply only. Each also generates five samples per prompt with identical decoding settings. This comparison is fair across models, unlike the validation losses above. The C2 weights were not available, so C4 stands in for the subject-line models.

**Extended evaluation:** [`evaluate.py`](evaluate.py) generates five samples per prompt with matched decoding settings, and scores every model on the same test sets using subject-line-only loss. Its results are not part of the tables below.

---

## Results

### Training

![Training and validation loss for Conditions 2 and 4](loss_curves.png)

| Run | Epoch | Training loss | Validation loss | Validation perplexity |
| --- | --- | --- | --- | --- |
| C2 and C3 (full AESLC) | 1 | 3.292 | 3.268 | 26.3 |
| | 2 | 3.126 | 3.212 | 24.8 |
| | 3 | 2.978 | **3.201** | **24.6** |
| C4 (filtered AESLC) | 1 | 3.663 | 3.553 | 34.9 |
| | 2 | 3.360 | 3.473 | 32.2 |
| | 3 | 3.262 | **3.465** | **32.0** |

Validation loss fell every epoch in both runs, and most of the gain came before epoch 3. In C2, training loss was still falling faster than validation loss, so more epochs would probably start to overfit.

### Outputs
Long outputs are shortened here. Full text is in [`results/sample_outputs.md`](results/sample_outputs.md).

| Prompt | C1: Baseline | C2: Fine-tuned | C3: + Penalty | C4: Filtered + Penalty |
| --- | --- | --- | --- | --- |
| "Hi, just wanted to follow up on the report from last week. Any update?" | "My reply is below. In the past year, I've been working hard on a new blog..." | "Currency Control: The Dow Jones Industrial Average has lost about 4.4%..." | "Rebecca Smith-Reed et al (Janet Kearney) - Dear Julie: We are pleased..." | "New York City" |
| "Dear Mr. Johnson, I am writing to inquire about the status of our contract renewal." | `<reply\|>` repeated | "We are pleased to announce that we have renewed our contract with DWR..." | "Loan Agreement - FERC Refund" | "Revised Contracts" |
| "Hey, are you free for lunch tomorrow? Let me know!" | "Lunar Starry Night [ edit ] [[Enter the library.]]..." | "I am a bit sleepy. I need to talk to you about a little something today..." | "Happy New Year!! 1:30-3pm (1/31) Lunch is provided..." | "Happy Thanksgiving--and Happy New Year!!!" |

Our reading of these outputs:

| | C1 | C2 | C3 | C4 |
| --- | --- | --- | --- | --- |
| Format | Web text or a repeated tag | Business email prose | Mix of prose and subject lines | Subject lines, all three |
| On topic | 0 of 3 | 1 of 3 (contract, with invented facts) | 2 of 3, loosely (contract, lunch) | 1 of 3 (contract) |
| Loops | 1 of 3 | 1 of 3 (Dow Jones) | 0 of 3 | 0 of 3 |

**Main finding for C1 to C4:** the format changes a lot across conditions. Relevance does not improve nearly as much.

### Condition 5: real replies

| Model | Reply loss | Perplexity on 1,091 held-out replies (lower is better) |
| --- | --- | --- |
| C1: Baseline | 4.048 | 57.3 |
| C4: Subject lines | 4.155 | 63.8 |
| **C5a: Real replies** | **3.350** | **28.5** |
| C5b: Real replies, masked loss | 3.415 | 30.4 |

To avoid picking favorites, this table shows sample 2 of 5 for every prompt. All samples are in [`results/condition5/samples.md`](results/condition5/samples.md).

| Prompt | C4: Subject lines | C5a: Real replies | C5b: Masked loss |
| --- | --- | --- | --- |
| Report follow-up | "RUSH REPORT" | "No problem - we do not have any results yet" | "No problem - we do not have any results yet" |
| Contract renewal | "Contract Renewal Status" | "I will try and contact you tomorrow afternoon - please let me know when your time is best for us (if possible). Thanks" | "Thanks for your help! Regards J" |
| Lunch invite | "Happy Thanksgiving!!!" | "Yes I am. But it is Friday afternoon and maybe the following day or so could be better..." | "Yes I am." |

Across the 15 samples, the median output was 5 words for C4, 43 for C5a, and 24 for C5b.

![Training and validation loss for Condition 5](results/condition5/loss_curves_c5.png)

**Main finding for C5:** changing the target changed the behavior. The same small model now writes in the form of a reply. It still invents names, times, and facts, and many replies do not answer the question.

---

## Discussion
**Why subject lines?** They were the training target. C4 produces them more consistently than C2. We think this is because C4 trained on short emails, so the subject line was a larger share of each example. We have not tested that directly.

**Did the follow-up support the claim?** Yes. With real replies as the target, GPT-2 wrote replies. C4 scored worse than plain GPT-2 at predicting replies (63.8 vs. 57.3), so training on subject lines moved the model away from the task we wanted.

**Masking did not help.** We expected scoring only the reply to improve results. C5b was slightly worse than C5a (30.4 vs. 28.5). The email text may act as extra training data for a small model, but we have not tested that. This is one run of each, so the gap could be noise.

**What the penalty did.** C2 kept restating the Dow Jones on the report prompt. C3 uses the same weights and did not loop on any prompt. It still did not answer the question.

**What the results show**
- Fine-tuning moved GPT-2 from web text toward workplace email.
- Decoding settings changed the output with no retraining.
- The filtered model gave the shortest and most consistent format.
- Training on real replies roughly halved perplexity on held-out replies compared with plain GPT-2.

**What the results do not show**
- That the model can write a reliable reply. C5 gets the form right more often than the content.
- That it adapts its tone to the reader.
- That cleaner data beats more data. C4 changed the topic filter, the email length, and some settings together, so we cannot say which one mattered.

---

## Limitations and Conclusions

| Limitation | Next step |
| --- | --- |
| C1 to C4 never saw a reply, because AESLC has none | Done in C5. Next, add earlier messages in the thread as context |
| Three prompts, with one sample each for C1 to C4 and five for C5 | Generate replies to at least 50 held-out emails and score them with ROUGE and blind human ratings |
| C3 and C4 differ in data, email length, input limit, temperature, and output limit | Change one factor at a time |
| One training run per condition | Repeat with several seeds, especially C5a vs. C5b |
| C2 was not scored on the C5 test set. Both datasets come from Enron, so C4 may have seen some test emails in training | Score C2 as well, and remove overlapping emails |
| GPT-2 small is limited and can invent facts | Try a larger modern model with LoRA, then preference tuning such as DPO for tone |
| Enron email reflects one company in the early 2000s | Test on email from other organizations |

**Appropriate use:** this is a demonstration of how training data shapes a language model. There is no safety filter, and the outputs should not be sent to anyone without review.

**Conclusions**
1. Fine-tuning changes what a model writes quickly. Less than an hour of training moved GPT-2 from web text to workplace email.
2. The model learns the target it is given. We wanted replies, trained on subject lines, and got subject lines. When we trained on replies, we got replies.
3. Decoding settings matter, but they cannot fix a mismatch in the data.

---

## Setup and Execution

### Run the demo locally
Works on CPU or GPU.
```bash
git clone https://github.com/dbyers15/email-reply-generator.git
cd email-reply-generator
pip install -r requirements.txt
python app.py
```
Open the URL printed in the terminal (usually http://127.0.0.1:7860).

### Reproduce the training
1. Open `EmailReplyGenerator.ipynb` in [Google Colab](https://colab.research.google.com/).
2. Select a T4 GPU under Runtime → Change runtime type.
3. Run the cells in order. Cells are labeled by condition, and training takes about an hour in total.
4. The last two cells push to HuggingFace. Skip them, or change the model name to your own account.

No seed was fixed for C1 to C4, so regenerated outputs will differ from the ones shown here.

**Condition 5:** download EER-2025 from [Zenodo](https://doi.org/10.5281/zenodo.16853650). Open `Condition5_RealReplies.ipynb` in Colab with a T4 GPU, choose Run all, and upload the dataset zip or CSV when asked. It uses seed 42.

### Run the extended evaluation
This needs the Condition 2 weights that the notebook saves to `./gpt2-email-final`. A GPU is recommended.
```bash
pip install -r requirements-train.txt
python evaluate.py
```

### Files
```
EmailReplyGenerator.ipynb   Training and outputs for C1 to C4
Condition5_RealReplies.ipynb   Training and evaluation for Condition 5
app.py                      Gradio demo (Condition 4)
evaluate.py                 Extended evaluation
loss_curves.png             Training and validation loss
results/sample_outputs.md   Full outputs for C1 to C4
results/condition5/         Scores, samples, and loss curves for C5
requirements.txt            Demo dependencies
requirements-train.txt      Training and evaluation dependencies
GPT-2 Email Reply Generator.pdf   Presentation slides
```

---

## Team Contributions
| Member | Contribution |
| --- | --- |
| Danny Byers | Project setup, training pipeline (Conditions 2 and 4), GitHub repo, dataset filtering strategy |
| Sean Murphy | HuggingFace Space demo (`app.py`), Condition 3 inference tuning, requirements |
| Nick Perrotta | Condition 1 baseline, presentation demo segment, results analysis and discussion, Condition 5 follow-up |

---

## Sources and Licenses
| Resource | Source | License |
| --- | --- | --- |
| GPT-2 small | [`gpt2`](https://huggingface.co/gpt2) | MIT |
| Our fine-tuned model (C4) | [`dbyers15/gpt2-email-reply`](https://huggingface.co/dbyers15/gpt2-email-reply) | Derived from GPT-2 |
| AESLC dataset | [`Yale-LILY/aeslc`](https://huggingface.co/datasets/Yale-LILY/aeslc) | Listed as "unknown" on its dataset card. Used here for coursework. |
| Enron Email-Reply Dataset (EER-2025) | [Zenodo](https://doi.org/10.5281/zenodo.16853650) | CC BY 4.0. We filtered and split the data. |
| HuggingFace Transformers | [GitHub](https://github.com/huggingface/transformers) | Apache 2.0 |

**References**
- Chen, M. X., et al. (2019). Gmail Smart Compose: Real-Time Assisted Writing. KDD.
- Devlin, J., et al. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. NAACL.
- Ilie, O.-M. (2025). Enron Email-Reply Dataset (EER-2025). Zenodo. https://doi.org/10.5281/zenodo.16853650
- Kannan, A., et al. (2016). Smart Reply: Automated Response Suggestion for Email. KDD.
- Radford, A., et al. (2019). Language Models are Unsupervised Multitask Learners. OpenAI.
- Wolf, T., et al. (2020). Transformers: State-of-the-Art Natural Language Processing. EMNLP.
- Zhang, R., & Tetreault, J. (2019). [This Email Could Save Your Life: Introducing the Task of Email Subject Line Generation](https://arxiv.org/abs/1906.03497). ACL.
