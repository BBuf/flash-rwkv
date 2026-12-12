"""Run with CUDA-enabled PyTorch and a compatible nvcc. No FLA or model required."""
import unittest

import torch

from flash_rwkv import rwkv5_cuda_linear_attention, rwkv6_cuda_linear_attention


def reference(r, k, v, decay, first, state):
    """State is stored as [batch, head, value, key] in both CUDA operators."""
    batch, heads, width, _ = state.shape
    r, k, v = [x.float().view(batch, -1, heads, width) for x in (r, k, v)]
    first = first.float().view(heads, 1, width)
    decay = torch.exp(-torch.exp(decay.float())).reshape(-1, heads, width)
    decay = decay.expand(batch * r.shape[1], -1, -1).view_as(r)
    outputs = []
    for t in range(r.shape[1]):
        update = v[:, t, :, :, None] * k[:, t, :, None, :]
        outputs.append(((state + first * update) * r[:, t, :, None, :]).sum(dim=-1))
        state = state * decay[:, t, :, None, :] + update
    return torch.stack(outputs, dim=1), state


class BatchStateTest(unittest.TestCase):
    @torch.no_grad()
    def test_nonzero_state(self):
        for generation, operator in [(5, rwkv5_cuda_linear_attention),
                                     (6, rwkv6_cuda_linear_attention)]:
            for dtype in (torch.float32, torch.float16, torch.bfloat16):
                if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
                    continue
                for batch, transposed in [(1, False), (3, False), (3, True)]:
                    with self.subTest(generation=generation, dtype=dtype, batch=batch,
                                      transposed=transposed):
                        self.check_forward(operator, generation, dtype, batch, transposed)

    def check_forward(self, operator, generation, dtype, batch, transposed):
        steps, heads, width = 7, 2, 64
        torch.manual_seed(123)
        shape = (batch, steps, heads * width)
        r, k, v = [(torch.randn(shape, device="cuda") / 8).to(dtype) for _ in range(3)]
        first = torch.randn((heads, width), device="cuda", dtype=dtype)
        if generation == 5:
            first = first.flatten()
        decay = torch.randn((heads * width,) if generation == 5 else shape, device="cuda")
        # Each batch has a distinct non-symmetric state. Keep an independent
        # copy so the input immutability check also catches an in-place update.
        state = torch.randn(batch, heads, width, width, device="cuda")
        if transposed:
            state = state.transpose(-2, -1)
        original = state.clone()
        expected, expected_state = reference(r, k, v, decay, first, state)
        actual, final = operator(r, k, v, decay, first, state)
        torch.testing.assert_close(state, original, atol=0, rtol=0)
        torch.testing.assert_close(final, expected_state, atol=2e-6, rtol=2e-5)
        torch.testing.assert_close(actual.view_as(expected), expected.to(dtype),
                                   atol=2e-5, rtol=0.01 if dtype != torch.float32 else 2e-5)
        continued = state
        chunks = []
        for start, end in ((0, 3), (3, 6), (6, 7)):
            qkv = [x[:, start:end].contiguous() for x in (r, k, v)]
            w = decay if generation == 5 else decay[:, start:end].contiguous()
            out, continued = operator(*qkv, w, first, continued)
            chunks.append(out)
        torch.testing.assert_close(torch.cat(chunks, dim=1), actual, atol=0, rtol=0)
        torch.testing.assert_close(continued, final, atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
