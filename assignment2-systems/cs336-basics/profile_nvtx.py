"""Run the existing benchmark with per-layer NVTX ranges (single config or queue)."""
from contextlib import ExitStack
from functools import wraps
from pathlib import Path
import sys
from unittest.mock import patch

from torch.cuda import nvtx

from cs336_basics import model, nn_utils, optimizer


def _backward_ranges(block, name):
    # A range handle can cross autograd worker threads, unlike a push/pop pair.
    pending = []

    def begin(module, grad_output):
        pending.append(nvtx.range_start(name))

    def end(module, grad_input, grad_output):
        nvtx.range_end(pending.pop())

    block.register_full_backward_pre_hook(begin)
    block.register_full_backward_hook(end)


def _label_layers(network):
    for index, block in enumerate(network.layers):
        name = f"TransformerBlock[{index:02d}]"
        for path, child in block.named_modules():
            if isinstance(child, model.RotaryEmbedding):
                continue  # Shared by all layers.
            child._profile_name = f"{name}.{path}" if path else name
        _backward_ranges(block, f"Backward/{name}")


def _wrap(original, label):
    @wraps(original)
    def measured(*args, **kwargs):
        name = label(args[0]) if callable(label) else label
        with nvtx.range(name):
            return original(*args, **kwargs)

    return measured


def _forward_name(module):
    return "Forward/" + getattr(module, "_profile_name", type(module).__name__)


def instrument(stack):
    original_init = model.BasicsTransformerLM.__init__

    @wraps(original_init)
    def initialize(network, *args, **kwargs):
        original_init(network, *args, **kwargs)
        _label_layers(network)

    stack.enter_context(patch.object(model.BasicsTransformerLM, "__init__", initialize))
    for cls in (
        model.BasicsTransformerLM, model.TransformerBlock, model.CausalMultiHeadSelfAttention,
        model.SwiGLU, model.RMSNorm, model.Linear, model.Embedding, model.RotaryEmbedding,
    ):
        stack.enter_context(patch.object(cls, "forward", _wrap(cls.forward, _forward_name)))

    for owner, attr, label in (
        (model, "scaled_dot_product_attention", "Attention/SDPA"),
        (model, "softmax", "Attention/Softmax"),
        (model, "silu", "FFN/SiLU"),
        (nn_utils, "cross_entropy", "Loss/CrossEntropy"),
        (optimizer.AdamW, "step", "Optimizer/AdamW"),
        (optimizer.AdamW, "zero_grad", "Optimizer/ZeroGrad"),
    ):
        stack.enter_context(patch.object(owner, attr, _wrap(getattr(owner, attr), label)))


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cs336_systems"))
    import benchmark

    # run_queue uses its module file as the child process entry point.
    with ExitStack() as stack:
        stack.enter_context(patch.object(benchmark, "__file__", __file__))
        instrument(stack)
        benchmark.main()
