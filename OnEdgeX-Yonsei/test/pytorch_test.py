import gc
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

gc.collect()
torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()
torch.cuda.synchronize()

model_name = "Qwen/Qwen3-0.6B"
device = "cuda"
dtype = torch.float32
seq_len = 2048

tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=dtype,
    trust_remote_code=True,
).to(device)
model.eval()

inputs = tokenizer(
    "Hello world",
    return_tensors="pt",
    padding="max_length",
    max_length=seq_len,
    truncation=True,
)
inputs = {k: v.to(device) for k, v in inputs.items()}

torch.cuda.reset_peak_memory_stats()
with torch.no_grad():
    model(**inputs, use_cache=True)

peak = torch.cuda.max_memory_allocated()
print(f"Peak GPU memory (with KV cache): {peak / 1024**3:.2f} GB")
