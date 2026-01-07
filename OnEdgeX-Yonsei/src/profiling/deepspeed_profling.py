import torch
from transformers import AutoModelForCausalLM
from deepspeed.profiling.flops_profiler import get_model_profile


def load_model(model_name: str, device="cpu", dtype=torch.float16):
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype
    )
    model.eval()
    model.to(device)
    return model


def profile_prefill(
    model,
    seq_len: int,
    batch_size: int = 1,
    device="cpu",
):
    """
    Prefill stage:
    - input: (B, L)
    - attention cost ~ O(L^2)
    """
    vocab_size = model.config.vocab_size

    input_ids = torch.randint(
        low=0,
        high=vocab_size,
        size=(batch_size, seq_len),
        device=device
    )

    flops, macs, params = get_model_profile(
        model=model,
        args=(input_ids,),
        print_profile=True,
        detailed=True
    )

    return {
        "stage": "prefill",
        "seq_len": seq_len,
        "batch_size": batch_size,
        "flops": flops,
        "macs": macs,
        "params": params,
    }


def profile_decode(
    model,
    past_seq_len: int,
    batch_size: int = 1,
    device="cpu",
):
    """
    Decode stage (1 token):
    - input: (B, 1)
    - KV cache enabled
    - attention cost ~ O(L)
    """
    vocab_size = model.config.vocab_size

    # 1️⃣ Build KV cache using prefill
    prefill_ids = torch.randint(
        low=0,
        high=vocab_size,
        size=(batch_size, past_seq_len),
        device=device
    )

    with torch.no_grad():
        outputs = model(
            prefill_ids,
            use_cache=True
        )
        past_key_values = outputs.past_key_values

    # 2️⃣ Decode 1 token
    decode_ids = torch.randint(
        low=0,
        high=vocab_size,
        size=(batch_size, 1),
        device=device
    )

    flops, macs, params = get_model_profile(
        model=model,
        args=(decode_ids,),
        kwargs={
            "past_key_values": past_key_values,
            "use_cache": True
        },
        print_profile=True,
        detailed=True
    )

    return {
        "stage": "decode",
        "past_seq_len": past_seq_len,
        "batch_size": batch_size,
        "flops": flops,
        "macs": macs,
        "params": params,
    }


def main():
    # model_name = "Qwen/Qwen3-0.6B"
    # model_name = "gpt2"
    # model_name = "meta-llama/Llama-2-7b"
    # model_name = "meta-llama/Llama-3.2-3B"
    model_name = 'meta-llama/Llama-2-7b'
    
    device = "cpu"  # or "cuda"
    dtype = torch.float32

    model = load_model(model_name, device=device, dtype=dtype)

    print("\n================ Prefill =================")
    prefill_result = profile_prefill(
        model,
        seq_len=512,
        batch_size=1,
        device=device
    )

    print("\n================ Decode =================")
    decode_result = profile_decode(
        model,
        past_seq_len=512,
        batch_size=1,
        device=device
    )

    print("\n================ Summary =================")
    for r in [prefill_result, decode_result]:
        print(
            f"[{r['stage']}] "
            f"FLOPs={r['flops']}FLOPs | "
            f"MACs={r['macs']}"
        )


if __name__ == "__main__":
    main()
