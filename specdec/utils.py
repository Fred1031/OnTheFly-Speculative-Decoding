"""Device selection, timing, sampling helpers and model loading."""

import os
import subprocess
import time
import torch
from torch.nn import functional as F
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
)

os.environ["TOKENIZERS_PARALLELISM"] = "false"

device = torch.device(
    "mps"
    if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available() else "cpu"
)

# Target-model precision: BF16 where the hardware supports it (NVIDIA Ampere and later,
# Apple silicon with BF16), FP16 on older GPUs, FP32 on CPU (no half-precision GEMM).
if device.type == "cuda":
    if torch.cuda.get_device_capability(0)[0] >= 8:
        dtype = torch.bfloat16
    else:
        dtype = torch.float16
elif device.type == "mps":
    command = 'sysctl -a | grep "hw.optional.arm.FEAT_BF16"'
    process = subprocess.Popen(command, stdout=subprocess.PIPE, shell=True)
    output, error = process.communicate()

    if output.decode("utf-8").strip().endswith("1"):
        dtype = torch.bfloat16
    else:
        dtype = torch.float16
else:
    dtype = torch.float32


def get_gpu_name():
    """Device name used in log file names"""
    if device.type == "cuda":
        gpu_name = torch.cuda.get_device_name(0)
        return gpu_name.replace(" ", "_")
    elif device.type == "mps":
        return "mps"
    return "cpu"


def touch():
    """Synchronization primitives for the respective backends when timing routines"""
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def torch_timer():
    """Timer for the respective backends"""
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter()


def warmup():
    """Warm up the device before a timed run"""
    A = torch.randn(2048, 2048, device=device, dtype=dtype)
    B = torch.randn(2048, 2048, device=device, dtype=dtype)
    touch()
    for _ in range(10):
        C = A @ B
        del C
    touch()


def max_fn(x):
    """Normalized positive part of x"""
    x_max = torch.where(x > 0, x, 0)
    return x_max / torch.sum(x_max)


def sample(p, deterministic=True):
    """Sample from the distribution"""
    if deterministic:
        return torch.argmax(p).unsqueeze(0).unsqueeze(0)
    return torch.multinomial(p, 1)


def norm_logits(logits, temperature, eps=1e-10):
    """Softmax with temperature"""
    if temperature == 0.0:
        return F.softmax(logits, dim=1)
    logits = logits / (temperature + eps)
    logits = F.softmax(logits, dim=1)
    return logits


def calculate_average(values):
    """Mean of a sequence (0 for an empty sequence)"""
    if len(values) == 0:
        return 0
    return sum(values) / len(values)


def load_models(
    draft_model_path,
    target_model_path,
    load_one=False,
    use_fa=False,
    use_4bit=False,
    use_8bit=False,
):
    """Load the tokenizer, the draft model and the target model.
    With load_one=True only the target model is loaded (draft model is None)."""
    tokenizer = AutoTokenizer.from_pretrained(target_model_path)

    opt_args = {"torch_dtype": dtype}
    if use_8bit:
        quantization_config = BitsAndBytesConfig(
            load_in_8bit=True, llm_int8_threshold=200.0
        )
        opt_args["quantization_config"] = quantization_config
        opt_args["torch_dtype"] = torch.float32
    if use_4bit:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            llm_int4_threshold=200.0,
        )
        opt_args["quantization_config"] = quantization_config
        opt_args["torch_dtype"] = torch.float32
    if use_fa:
        opt_args["attn_implementation"] = "flash_attention_2"

    target_model = AutoModelForCausalLM.from_pretrained(
        target_model_path,
        device_map=device,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
        **opt_args,
    ).eval()

    if load_one:
        return tokenizer, None, target_model

    draft_model = AutoModelForCausalLM.from_pretrained(
        draft_model_path,
        device_map=device,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    ).eval()

    if device.type == "cuda":
        print(f"Memory allocated: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
    return tokenizer, draft_model, target_model
