import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

model_id = "Qwen/Qwen3-0.6B"

# tokenizer 로드
tokenizer = AutoTokenizer.from_pretrained(
    model_id,
    trust_remote_code=True
)

# model 로드 (CPU)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    trust_remote_code=True,
    torch_dtype=torch.float32,   # CPU에서는 float32 권장
    device_map="cpu"
)

model.eval()

# 입력 프롬프트
prompt = "Explain out-of-order execution in simple terms."

inputs = tokenizer(
    prompt,
    return_tensors="pt"
)

# CPU inference
with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=128,
        do_sample=True,
        temperature=0.7,
        top_p=0.9
    )

# 디코딩
result = tokenizer.decode(outputs[0], skip_special_tokens=True)
print(result)

