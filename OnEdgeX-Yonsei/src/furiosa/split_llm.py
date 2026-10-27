"""furiosa-llm(FXB) 로 못 돌리는 LLM 을 CPU 구간 + NPU 구간으로 나눠 prefill 실행 (SDK 2026.4).

FXB 는 층 하나(QKV 투영 + bias + RoPE + KV 쓰기)를 손으로 짠 커널 하나로 돌려서 중간에 CPU 연산을
끼울 수 없다. 여기서는 furiosa.torch 범용 컴파일러로 HF 모델을 직접 올린다.
  CPU : 임베딩 조회(vocab gather), causal mask(bool and), RoPE cos/sin  -- NPU 컴파일러가 못 받거나
        그래프를 터뜨리는 부분
  NPU : 디코더 층마다 CompileModule 하나 + 마지막 norm/lm_head. 모델 전체를 한 그래프로 컴파일하면
        컴파일러가 "memory explosion" 으로 죽어서 층 단위로 자른다.
KV 캐시가 없으므로 prefill(한 번의 forward)만 잰다. decode 시간은 furiosa-llm 경로에만 있다.
"""
from __future__ import annotations

from typing import Any

DEVICE = "furiosa:0"
CPU_PARTS = "embedding, causal mask, RoPE cos/sin"


def _first(o: Any) -> Any:
    return o[0] if isinstance(o, (list, tuple)) else o


class SplitPrefill:
    """build() 로 층마다 컴파일, __call__ 은 hidden(CPU) -> NPU 층들 -> logits(CPU)."""

    def __init__(self, hf_id: str, seq_len: int, fusion: int = 4, device: str = DEVICE):
        import torch
        from transformers import AutoModelForCausalLM

        self.torch, self.device, self.seq_len, self.fusion = torch, device, seq_len, fusion
        # eager attention = 행렬곱 + softmax (NPU 가 받는 꼴), SDPA 는 쓰지 않는다
        self.model = AutoModelForCausalLM.from_pretrained(
            hf_id, dtype=torch.bfloat16, attn_implementation="eager").eval()
        self.mask = torch.full((1, 1, seq_len, seq_len), float("-inf"), dtype=torch.bfloat16).triu(1)
        self.layers: list = []
        self.head = None

    def cpu_part(self, ids):
        """CPU 구간: 임베딩 + RoPE cos/sin."""
        torch = self.torch
        with torch.no_grad():
            h = self.model.get_input_embeddings()(ids)
            cos, sin = self.model.model.rotary_emb(h, torch.arange(ids.shape[1])[None])
        return h, cos, sin

    def build(self, ids) -> None:
        import furiosa.torch as ft

        torch, model = self.torch, self.model

        class Layer(torch.nn.Module):
            def __init__(s, layer):
                super().__init__()
                s.layer = layer

            def forward(s, h, cos, sin, mask):
                return _first(s.layer(h, attention_mask=mask, position_embeddings=(cos, sin), use_cache=False))

        class Head(torch.nn.Module):
            def __init__(s, norm, lm_head):
                super().__init__()
                s.norm, s.lm_head = norm, lm_head

            def forward(s, h):
                return s.lm_head(s.norm(h))

        def compile_(m, args):
            cm = ft.CompileModule.from_exported(torch.export.export(m, args))
            cm.to(self.device)
            return cm

        ft.set_fusion(self.fusion)
        h, cos, sin = self.cpu_part(ids)
        with torch.no_grad():
            x = h
            for layer in model.model.layers:
                m = Layer(layer).eval()
                self.layers.append(compile_(m, (x, cos, sin, self.mask)))
                x = m(x, cos, sin, self.mask)   # 다음 층 export 용 예시 입력
            self.head = compile_(Head(model.model.norm, model.lm_head).eval(), (x,))
        self._rope = (cos.to(self.device), sin.to(self.device), self.mask.to(self.device))

    def __call__(self, ids):
        h, _, _ = self.cpu_part(ids)
        cos, sin, mask = self._rope
        with self.torch.no_grad():
            x = h.to(self.device)
            for cm in self.layers:
                x = _first(cm(x, cos, sin, mask))
            return _first(self.head(x)).to("cpu")

    def npu_weight_bytes(self) -> int:
        """NPU 에 올라가는 가중치 = 디코더 층 + 마지막 norm + lm_head (임베딩 테이블은 CPU)."""
        m = self.model
        mods = [*m.model.layers, m.model.norm, m.lm_head]
        return sum(p.numel() * p.element_size() for mod in mods for p in mod.parameters())

    def io_bytes(self, ids) -> int:
        """한 번의 prefill 에서 NPU 로 오가는 텐서: 첫 hidden + cos/sin + mask 입력, logits 출력."""
        h, cos, sin = self.cpu_part(ids)
        vocab = self.model.lm_head.out_features
        return sum(t.numel() * t.element_size() for t in (h, cos, sin, self.mask)) \
            + h.shape[0] * h.shape[1] * vocab * h.element_size()
