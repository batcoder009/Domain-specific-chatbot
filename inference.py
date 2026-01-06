import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_PATH = "chatbot_model"

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForCausalLM.from_pretrained(MODEL_PATH)
model.eval()

def chat(question):
    prompt = f"Instruction: {question}\nResponse:"
    inputs = tokenizer(prompt, return_tensors="pt")

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=60,
            temperature=0.7,
            do_sample=True
        )

    return tokenizer.decode(output[0], skip_special_tokens=True)
