import time, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

name = "Qwen/Qwen2.5-0.5B-Instruct"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32).eval()
print("hidden_size:", model.config.hidden_size)   # expect 896

msgs = [{"role": "user", "content": "What is the capital of Nepal?"}]
text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
enc = tok(text, return_tensors="pt")
t0 = time.time()
with torch.no_grad():
    out = model.generate(**enc, max_new_tokens=32, do_sample=False)
print(tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True))
print(f"{time.time()-t0:.1f}s")