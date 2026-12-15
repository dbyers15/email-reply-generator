# app.py - GPT-2 email demo (Condition 4). Runs on HuggingFace ZeroGPU, a local GPU, or CPU.
import gradio as gr
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    import spaces  # only needed on HuggingFace ZeroGPU
    gpu = spaces.GPU
except ImportError:
    def gpu(fn):
        return fn

MODEL = "dbyers15/gpt2-email-reply"
SEP_TOKEN = "<|reply|>"
MAX_INPUT_TOKENS = 400

tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL)
model.eval()
SEP_ID = tokenizer.convert_tokens_to_ids(SEP_TOKEN)


@gpu
def generate_reply(email_text, temperature, max_tokens):
    if not email_text.strip():
        return "Please paste an email first."
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    # Truncate the email first, then add the separator, so long emails never lose it.
    ids = tokenizer(email_text.strip(), truncation=True, max_length=MAX_INPUT_TOKENS)["input_ids"]
    input_ids = torch.tensor([ids + [SEP_ID]], device=device)
    with torch.no_grad():
        output = model.generate(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            max_new_tokens=int(max_tokens),
            temperature=float(temperature),
            top_k=50,
            do_sample=True,
            repetition_penalty=1.3,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
    # Decode only the newly generated tokens.
    return tokenizer.decode(output[0][input_ids.shape[1]:], skip_special_tokens=True).strip()


with gr.Blocks(title="GPT-2 Email Generator") as demo:
    gr.Markdown("""
    # 📧 GPT-2 Email Generator
    GPT-2 small fine-tuned on filtered Enron emails (Condition 4 in our project).
    Paste an email and click **Generate**. The model was trained on (email, subject line) pairs,
    so expect short, subject-line-style output instead of a full reply.
    """)
    with gr.Row():
        with gr.Column():
            email_input = gr.Textbox(
                label="Received Email",
                placeholder="Paste an email...",
                lines=8,
            )
            with gr.Row():
                temp_slider = gr.Slider(
                    minimum=0.5, maximum=1.5, value=0.75, step=0.05,
                    label="Temperature (higher = more random)",
                )
                tokens_slider = gr.Slider(
                    minimum=30, maximum=150, value=80, step=10,
                    label="Max output length (tokens)",
                )
            generate_btn = gr.Button("Generate", variant="primary")
        with gr.Column():
            reply_output = gr.Textbox(label="Model Output", lines=10, interactive=False)
    gr.Examples(
        examples=[
            ["Hi, just wanted to follow up on the report from last week. Any update?", 0.75, 80],
            ["Dear Mr. Johnson, I am writing to formally inquire about the status of our contract renewal.", 0.7, 100],
            ["Hey! Are you free for lunch tomorrow? Let me know!", 0.8, 60],
            ["Please review the attached slides and send me your feedback before Friday's meeting.", 0.75, 80],
        ],
        inputs=[email_input, temp_slider, tokens_slider],
    )
    generate_btn.click(
        fn=generate_reply,
        inputs=[email_input, temp_slider, tokens_slider],
        outputs=reply_output,
    )

if __name__ == "__main__":
    demo.launch()
