# app.py - GPT-2 Email Reply Generator (ZeroGPU compatible)
import gradio as gr
import spaces
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL = "dbyers15/gpt2-email-reply"
SEP_TOKEN = "<|reply|>"

tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL)
model.eval()

@spaces.GPU
def generate_reply(email_text, temperature, max_tokens):
    if not email_text.strip():
        return "Please paste an email to reply to."
    prompt = f"{email_text.strip()}{SEP_TOKEN}"
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=400)
    inputs = {k: v.to("cuda") for k, v in inputs.items()}
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=int(max_tokens),
            temperature=float(temperature),
            top_k=50,
            do_sample=True,
            repetition_penalty=1.3,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id,
        )
    full_text = tokenizer.decode(output[0], skip_special_tokens=True)
    if SEP_TOKEN in full_text:
        return full_text.split(SEP_TOKEN)[-1].strip()
    return full_text[len(email_text):].strip()

with gr.Blocks(theme=gr.themes.Soft(), title="GPT-2 Email Reply Generator") as demo:
    gr.Markdown("""
    # 📧 GPT-2 Email Reply Generator
    Fine-tuned on the Enron email corpus to generate contextually appropriate reply drafts.
    Paste any email below and click **Generate Reply**.
    """)
    with gr.Row():
        with gr.Column():
            email_input = gr.Textbox(
                label="Received Email",
                placeholder="Paste the email you want to reply to...",
                lines=8,
            )
            with gr.Row():
                temp_slider = gr.Slider(
                    minimum=0.5, maximum=1.5, value=0.75, step=0.05,
                    label="Temperature (higher = more creative)"
                )
                tokens_slider = gr.Slider(
                    minimum=30, maximum=150, value=80, step=10,
                    label="Max reply length (tokens)"
                )
            generate_btn = gr.Button("Generate Reply", variant="primary")
        with gr.Column():
            reply_output = gr.Textbox(
                label="Generated Reply Draft",
                lines=10,
                interactive=False,
            )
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

demo.launch()