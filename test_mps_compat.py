#!/usr/bin/env python3
"""
MPS Compatibility Test for LatentMAS on Apple Silicon.

Tests that key operations work on the MPS backend:
1. MPS availability
2. Model loading and inference
3. Hidden state extraction
4. KV cache manipulation (concat, slice)
5. Latent space realignment matrix computation
6. Memory usage reporting
"""

import sys
import time

import torch


def header(msg):
    print(f"\n{'='*60}")
    print(f"  {msg}")
    print(f"{'='*60}")


def test_mps_available():
    header("Test 1: MPS Availability")
    if not torch.backends.mps.is_available():
        print("FAIL: MPS is not available on this system.")
        print("  - Ensure you are on Apple Silicon (M1/M2/M3/M4)")
        print("  - Ensure macOS >= 12.3")
        print("  - Ensure PyTorch >= 1.12 with MPS support")
        return False
    print(f"PASS: MPS is available")
    print(f"  PyTorch version: {torch.__version__}")
    print(f"  MPS built: {torch.backends.mps.is_built()}")
    return True


def test_basic_tensor_ops():
    header("Test 2: Basic Tensor Operations on MPS")
    device = torch.device("mps")

    # Basic creation and arithmetic
    a = torch.randn(32, 128, device=device, dtype=torch.float16)
    b = torch.randn(128, 64, device=device, dtype=torch.float16)
    c = torch.matmul(a, b)
    assert c.shape == (32, 64), f"Expected (32, 64), got {c.shape}"
    print("PASS: matmul float16")

    # Softmax (attention-like)
    scores = torch.randn(2, 8, 64, 64, device=device, dtype=torch.float16)
    attn = torch.nn.functional.softmax(scores, dim=-1)
    assert attn.shape == scores.shape
    print("PASS: softmax float16")

    # Concatenation (KV cache style)
    k1 = torch.randn(2, 8, 32, 64, device=device, dtype=torch.float16)
    k2 = torch.randn(2, 8, 16, 64, device=device, dtype=torch.float16)
    k_cat = torch.cat([k1, k2], dim=2)
    assert k_cat.shape == (2, 8, 48, 64)
    print("PASS: KV cache concatenation")

    # Slicing
    k_sliced = k_cat[..., -16:, :]
    assert k_sliced.shape == (2, 8, 16, 64)
    print("PASS: KV cache slicing")

    # Norm
    vec = torch.randn(2, 4096, device=device, dtype=torch.float32)
    n = vec.norm(dim=-1, keepdim=True)
    assert n.shape == (2, 1)
    print("PASS: vector norm")

    return True


def test_model_loading():
    header("Test 3: Model Loading and Inference")
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError:
        print("SKIP: transformers not installed")
        return True

    device = torch.device("mps")
    model_name = "Qwen/Qwen3-0.6B"

    print(f"Loading tokenizer for {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"Loading model {model_name} with float16...")
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
    )
    model.to(device)
    model.eval()
    load_time = time.time() - t0
    print(f"  Model loaded in {load_time:.1f}s")

    # Memory check
    mem_gb = torch.mps.driver_allocated_memory() / 1024**3
    print(f"  MPS memory used: {mem_gb:.2f} GB")

    # Simple generation
    print("Running inference...")
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "What is 2+2?"},
    ]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    input_ids = inputs["input_ids"].to(device)

    t0 = time.time()
    with torch.no_grad():
        outputs = model.generate(
            input_ids=input_ids,
            max_new_tokens=64,
            temperature=0.6,
            top_p=0.95,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
        )
    gen_time = time.time() - t0
    generated = tokenizer.decode(outputs[0][input_ids.shape[1]:], skip_special_tokens=True)
    print(f"  Generated ({gen_time:.1f}s): {generated[:100]}...")
    print("PASS: Model inference works on MPS")

    return model, tokenizer, device


def test_hidden_states(model, tokenizer, device):
    header("Test 4: Hidden State Extraction")
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Solve: 3 * 7 = ?"},
    ]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)

    with torch.no_grad():
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=True,
            output_hidden_states=True,
            return_dict=True,
        )

    n_layers = len(outputs.hidden_states)
    last_hidden = outputs.hidden_states[-1][:, -1, :]
    first_hidden = outputs.hidden_states[0][:, -1, :]
    print(f"  Number of hidden layers: {n_layers}")
    print(f"  Last hidden shape: {last_hidden.shape}")
    print(f"  First hidden shape: {first_hidden.shape}")
    print(f"  KV cache layers: {len(outputs.past_key_values)}")
    print(f"  KV cache shape per layer: {outputs.past_key_values[0][0].shape}")
    print("PASS: Hidden state extraction works")

    return outputs.past_key_values, last_hidden


def test_kv_cache_ops(past_kv, device):
    header("Test 5: KV Cache Manipulation")

    # Truncation (keep last N tokens)
    k = past_kv[0][0]
    original_len = k.shape[-2]
    tokens_to_keep = min(10, original_len)
    truncated = tuple(
        tuple(t[..., -tokens_to_keep:, :].contiguous() for t in layer)
        for layer in past_kv
    )
    new_len = truncated[0][0].shape[-2]
    print(f"  Original KV length: {original_len}, truncated to: {new_len}")
    assert new_len == tokens_to_keep
    print("PASS: KV cache truncation")

    # Concatenation with new entries
    extra_k = torch.randn_like(past_kv[0][0][:, :, :5, :])
    extra_v = torch.randn_like(past_kv[0][1][:, :, :5, :])
    cat_k = torch.cat([past_kv[0][0], extra_k], dim=2)
    cat_v = torch.cat([past_kv[0][1], extra_v], dim=2)
    assert cat_k.shape[-2] == original_len + 5
    print("PASS: KV cache concatenation")

    return True


def test_latent_realignment(model, device):
    header("Test 6: Latent Space Realignment Matrix")

    input_embeds = model.get_input_embeddings()
    output_embeds = model.get_output_embeddings()

    # Build on CPU (as the actual code does for MPS)
    input_weight = input_embeds.weight.detach().to(device="cpu", dtype=torch.float32)
    output_weight = output_embeds.weight.detach().to(device="cpu", dtype=torch.float32)

    print(f"  Input embedding shape: {input_weight.shape}")
    print(f"  Output embedding shape: {output_weight.shape}")

    t0 = time.time()
    gram = torch.matmul(output_weight.T, output_weight)
    reg = 1e-5 * torch.eye(gram.shape[0], device=gram.device, dtype=gram.dtype)
    gram = gram + reg
    rhs = torch.matmul(output_weight.T, input_weight)
    realign_matrix = torch.linalg.solve(gram, rhs)
    target_norm = input_weight.norm(dim=1).mean().detach()
    build_time = time.time() - t0

    print(f"  Realign matrix shape: {realign_matrix.shape}")
    print(f"  Target norm: {target_norm.item():.4f}")
    print(f"  Build time (CPU): {build_time:.2f}s")

    # Move to MPS and test application
    realign_matrix_mps = realign_matrix.to(device)
    hidden = torch.randn(1, realign_matrix_mps.shape[0], device=device, dtype=torch.float32)
    aligned = torch.matmul(hidden, realign_matrix_mps)
    aligned_norm = aligned.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    aligned = aligned * (target_norm.to(device) / aligned_norm)
    print(f"  Applied realignment on MPS: output shape {aligned.shape}")
    print("PASS: Latent realignment works")

    return True


def test_memory_report(device):
    header("Test 7: Memory Report")
    mem_gb = torch.mps.driver_allocated_memory() / 1024**3
    print(f"  MPS allocated memory: {mem_gb:.2f} GB")

    try:
        import psutil
        vm = psutil.virtual_memory()
        print(f"  System total RAM: {vm.total / 1024**3:.1f} GB")
        print(f"  System available RAM: {vm.available / 1024**3:.1f} GB")
        print(f"  System used RAM: {vm.used / 1024**3:.1f} GB")
    except ImportError:
        print("  (psutil not installed, skipping system memory info)")

    return True


def main():
    print("LatentMAS MPS Compatibility Test Suite")
    print(f"Python: {sys.version}")
    print(f"PyTorch: {torch.__version__}")

    results = {}

    # Test 1
    if not test_mps_available():
        print("\nABORT: MPS not available. Cannot continue tests.")
        sys.exit(1)
    results["mps_available"] = True

    # Test 2
    results["tensor_ops"] = test_basic_tensor_ops()

    # Test 3
    model = None
    tokenizer = None
    device = torch.device("mps")
    try:
        ret = test_model_loading()
        if isinstance(ret, tuple):
            model, tokenizer, device = ret
            results["model_loading"] = True
        else:
            results["model_loading"] = ret
    except Exception as e:
        print(f"FAIL: Model loading error: {e}")
        results["model_loading"] = False

    if model is None:
        print("\nModel not available, skipping model-dependent tests.")
        results["hidden_states"] = False
        results["kv_cache_ops"] = False
        results["latent_realignment"] = False
        results["memory_report"] = test_memory_report(device)
        _print_summary(results)
        return

    # Test 4
    past_kv = None
    try:
        past_kv, last_hidden = test_hidden_states(model, tokenizer, device)
        results["hidden_states"] = True
    except Exception as e:
        print(f"FAIL: {e}")
        results["hidden_states"] = False

    # Test 5 — depends on Test 4 producing past_kv
    if past_kv is not None:
        try:
            results["kv_cache_ops"] = test_kv_cache_ops(past_kv, device)
        except Exception as e:
            print(f"FAIL: {e}")
            results["kv_cache_ops"] = False
    else:
        print("SKIP: KV cache ops (no past_kv from Test 4)")
        results["kv_cache_ops"] = False

    # Test 6
    try:
        results["latent_realignment"] = test_latent_realignment(model, device)
    except Exception as e:
        print(f"FAIL: {e}")
        results["latent_realignment"] = False

    # Test 7
    results["memory_report"] = test_memory_report(device)

    # Cleanup
    del model
    torch.mps.empty_cache()

    _print_summary(results)


def _print_summary(results):
    header("SUMMARY")
    all_pass = True
    for name, passed in results.items():
        status = "PASS" if passed else "FAIL"
        if not passed:
            all_pass = False
        print(f"  [{status}] {name}")

    print()
    if all_pass:
        print("All tests passed! LatentMAS should work on MPS.")
    else:
        print("Some tests failed. Check the output above for details.")
    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
