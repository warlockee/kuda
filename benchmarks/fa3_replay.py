"""Compare six KUDA calls with pinned upstream FA3 and independent CPU FP64.

Capture uses the installed upstream extension. Replay uses KUDA and a plain
little-endian byte stream from capture. No pickle, build or network activity.
"""

import argparse
import hashlib
import inspect
import json
import math
import sys
from pathlib import Path

if __package__:
    from ._records import write_record
else:
    from _records import write_record

UPSTREAM = "0d0376354223f4be5ce48fb373f44753164431f9"
INTERFACE = "887eb85ea5380707a78cd15dc04169e654f4dee58f9bddab49a2ce71f1680e35"
CUTLASS = "7127592069c2fe01b041e174ba4345ef9b279671"
WIDTHS = (64, 96, 128)
TOL = {"float16": 0.003, "bfloat16": 0.02, "float32": 0.00005}
DENSE = ("causal", "full", "window", "splits", "grad")
OTHER = ("packed", "varlen", "combine", "cache", "paged")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def upstream():
    from importlib import import_module

    import torch

    from kuda import flash_attn_3 as adapter

    module = import_module("flash_attn_interface")
    ext = import_module("flash_attn_3._C")
    if sha(Path(module.__file__).read_bytes()) != INTERFACE:
        raise ValueError(f"Use the unmodified hopper Python interface at {UPSTREAM}")
    if module.flash_attn_3_gpu is not torch.ops.flash_attn_3:
        raise ValueError("Expected the registered CUDA extension")

    def params(mod, name):
        return [
            (p.name, p.kind, p.default)
            for p in inspect.signature(getattr(mod, name)).parameters.values()
        ]

    for name in adapter.__all__:
        if params(module, name) != params(adapter, name):
            raise ValueError(f"Signature drift in {name}")
    return module, {
        "upstream": UPSTREAM,
        "interface_sha256": INTERFACE,
        "extension_sha256": sha(Path(ext.__file__).read_bytes()),
        "signatures": sorted(adapter.__all__),
    }


def cases():
    for dtype in ("float16", "bfloat16"):
        for name in (*DENSE, *OTHER):
            for d in WIDTHS if name in DENSE else (64,):
                yield f"{dtype}-{name}-{d}", dtype, name, d


def tensor(seed, shape, dtype):
    """Generate identical FP inputs without relying on a device or library RNG."""
    import numpy as np
    import torch

    data = hashlib.shake_256(seed.encode()).digest(math.prod(shape) * 12)
    sums = np.frombuffer(data, np.uint8).reshape(-1, 12).sum(1, dtype=np.int32)
    return (torch.from_numpy(sums - 1530).reshape(shape).float() / 256).to(dtype)


def raw(t):
    import torch

    return t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()


def math_attention(q, k, v, causal, local=False):
    import torch

    m, n = q.size(1), k.size(1)
    k, v = (a.repeat_interleave(q.size(2) // a.size(2), 2).transpose(1, 2) for a in (k, v))
    z = (q.transpose(1, 2) @ k.mT) / math.sqrt(q.size(-1))
    shift = torch.arange(m)[:, None] + n - m - torch.arange(n)[None, :]
    if local:
        z = (2.5 * torch.tanh(z / 2.5)).masked_fill(shift > 23, -torch.inf)
    if causal:
        z = z.masked_fill(shift < 0, -torch.inf)
    return (z.softmax(-1) @ v).transpose(1, 2), z.logsumexp(-1)


def evaluate(api, case, inputs):
    import torch

    label, tag, op, d = case
    dtype = getattr(torch, tag)
    seq = 0

    def sample(*shape, fp32=False):
        nonlocal seq
        seq += 1
        x = tensor(f"kuda-fa3-v1/{label}/{seq}", shape, torch.float32 if fp32 else dtype)
        inputs.update(raw(x))
        return x

    def offsets(vals):
        return torch.tensor(vals, device="cuda", dtype=torch.int32)

    if op in DENSE:
        m, n, g = (127, 127, 4) if op == "full" else (131, 643 if op == "splits" else 197, 2)
        train = op == "grad"
        host = [sample(1, s, h, d) for s, h in ((m, 4), (n, g), (n, g))]
        x = [a.double().requires_grad_(train) for a in host]
        y = [a.cuda().requires_grad_(train) for a in host]
        ref = math_attention(*x, op != "full", op == "window")
        opts = {"window_size": (23, 0), "softcap": 2.5} if op == "window" else {}
        out = api.flash_attn_func(
            *y,
            causal=op != "full",
            return_attn_probs=True,
            num_splits=3 if op == "splits" else 1,
            **opts,
        )
        if train:
            grad = sample(1, m, 4, d)
            ref = (*ref, *torch.autograd.grad(ref[0], x, grad.double()))
            out = (*out, *torch.autograd.grad(out[0], y, grad.cuda()))
    elif op == "packed":
        a = sample(2, 111, 8, d)
        ref = math_attention(*a.double().split((4, 2, 2), dim=2), True)
        out = api.flash_attn_qkvpacked_func(
            a.cuda(), num_heads_q=4, causal=True, return_attn_probs=True
        )
    elif op == "varlen":
        cuq, cuk = [0, 5, 26, 133], [0, 19, 58, 219]
        q, k, v = sample(133, 4, d), sample(219, 2, d), sample(219, 2, d)
        parts = []
        for i in range(3):
            a, b, c, e = cuq[i], cuq[i + 1], cuk[i], cuk[i + 1]
            parts.append(
                math_attention(
                    q[None, a:b].double(), k[None, c:e].double(), v[None, c:e].double(), True
                )
            )
        ref = torch.cat([p[0][0] for p in parts]), torch.cat([p[1][0] for p in parts], dim=1)
        out = api.flash_attn_varlen_func(
            q.cuda(),
            k.cuda(),
            v.cuda(),
            offsets(cuq),
            offsets(cuk),
            107,
            161,
            causal=True,
            return_attn_probs=True,
        )
    elif op == "combine":
        x = sample(7, 2, 4, 43, d, fp32=True).transpose(2, 3)
        s = sample(7, 2, 4, 43, fp32=True).transpose(2, 3) * 10
        s[3:, 1, :, :] = -torch.inf
        ref = (x.double() * s.double().softmax(0)[..., None]).sum(0), s.double().logsumexp(0)
        out = api.flash_attn_combine(
            x.cuda(), s.transpose(2, 3).contiguous().cuda().transpose(2, 3), out_dtype=dtype
        )
    else:
        # Exercise the precomputed plan, page indirection and real cache mutation.
        capacity, m, page = 768, 3, 256
        old = [509, 512]
        q = sample(2, m, 4, d)
        caches = [sample(2, capacity, 2, d) for _ in range(2)]
        news = [sample(2, m, 2, d) for _ in range(2)]
        table = offsets([[3, 4, 5], [0, 1, 2]]) if op == "paged" else None
        pool = [
            t.cuda() if table is None else t.flip(0).view(-1, page, 2, d).cuda() for t in caches
        ]
        opts = {"causal": True, "cache_seqlens": offsets(old), "num_splits": 3}
        meta = api.get_scheduler_metadata(
            2,
            m,
            capacity,
            4,
            2,
            d,
            qkv_dtype=dtype,
            page_size=page if table is not None else None,
            max_seqlen_k_new=m,
            **opts,
        )
        out = api.flash_attn_with_kvcache(
            q.cuda(),
            *pool,
            *(a.cuda() for a in news),
            page_table=table,
            scheduler_metadata=meta,
            return_softmax_lse=True,
            **opts,
        )[:2]
        for original, new, t in zip(caches, news, pool, strict=True):
            for i, pos in enumerate(old):
                original[i, pos : pos + m] = new[i]
            actual = t.cpu()
            if table is not None:
                actual = actual.view_as(original).flip(0)
            if not torch.equal(actual, original):
                raise ValueError(f"Bad append for {label}")
        parts = [
            math_attention(
                q[i : i + 1].double(), *(t[i : i + 1, : n + m].double() for t in caches), True
            )
            for i, n in enumerate(old)
        ]
        ref = tuple(torch.cat(xs) for xs in zip(*parts, strict=True))
    actual = [a.detach().cpu().contiguous() for a in out]
    if len(ref) != len(actual) or len(actual) not in (2, 5) or actual[1].dtype != torch.float32:
        raise ValueError(f"Output structure changed for {label}")
    if any(t.dtype != dtype for i, t in enumerate(actual) if i != 1):
        raise ValueError(f"Output dtype changed for {label}")
    return actual, ref


def measure(name, actual, expected):
    import torch

    stats = {}
    names = ("out", "lse", "dq", "dk", "dv")[: len(actual)]
    for key, t, r in zip(names, actual, expected, strict=True):
        if t.shape != r.shape or not torch.isfinite(t).all():
            raise ValueError(f"Invalid {key} for {name}")
        diff = (t.double() - r.double()).abs()
        tol = TOL[str(t.dtype).split(".")[-1]]
        fraction = (diff / (tol + tol * r.double().abs())).amax().item()
        if not 0 <= fraction <= 1:
            raise ValueError(
                f"{name} {key} max_abs={diff.max().item()} used {fraction:.2f}x tolerance"
            )
        stats[key] = [float(diff.amax()), fraction]
    return stats


def images():
    import torch

    from kuda._driver import capability
    from kuda._paths import target

    result = {}
    for name in ("attention", "fa3"):
        path = target(name, capability(torch.device("cuda")))
        meta = json.loads(path.with_suffix(".json").read_bytes())
        digest = sha(path.read_bytes())
        if meta["sha256"] != digest:
            raise ValueError("Rebuild the offline images")
        result[name] = digest
        if "compiler" in result and result["compiler"] != meta["compiler"]:
            raise ValueError("Use the same compiler for both modules")
        result["compiler"] = meta["compiler"]
    return result


def main(action, folder, output):
    import torch

    if sys.byteorder != "little":
        raise ValueError("Expected a little-endian machine")
    sm = int("".join(map(str, torch.cuda.get_device_capability())))
    data = {
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(),
        "sm": sm,
        "action": action,
        "suite_sha256": sha(Path(__file__).read_bytes()),
        "results": {},
    }
    payload = bytearray()
    if action == "capture":
        if sm < 80:
            raise ValueError("Run the upstream reference on a supported GPU")
        folder.mkdir(parents=True, exist_ok=True)
        output = folder / "reference.json"
        api, info = upstream()
        data.update(info)
    else:
        from kuda import flash_attn_3 as api

        data["images"] = images()
        if action == "replay":
            info = json.loads((folder / "reference.json").read_bytes())
            if (
                info["upstream"] != UPSTREAM
                or info["interface_sha256"] != INTERFACE
                or info["suite_sha256"] != data["suite_sha256"]
            ):
                raise ValueError("Different reference revision or suite")
            payload = bytearray((folder / "reference.bin").read_bytes())
            if sha(payload) != info["outputs_sha256"]:
                raise ValueError("Corrupt reference")
            data["reference_sha256"] = info["outputs_sha256"]
    inputs, outputs = hashlib.sha256(), hashlib.sha256()
    pos = 0
    for case in cases():
        label = case[0]
        actual, expected = evaluate(api, case, inputs)
        entry = data["results"][label] = {"fp64": measure(label, actual, expected)}
        compared = []
        for t in actual:
            binary = raw(t)
            outputs.update(binary)
            if action == "capture":
                payload.extend(binary)
            elif action == "replay":
                compared.append(
                    torch.frombuffer(payload, dtype=t.dtype, count=t.numel(), offset=pos).view_as(t)
                )
            pos += len(binary)
        if action == "replay":
            entry["upstream"] = measure(label, actual, compared)
        print(label, "ok", flush=True)
    data.update(inputs_sha256=inputs.hexdigest(), outputs_sha256=outputs.hexdigest(), bytes=pos)
    if action == "capture":
        with (folder / "reference.bin").open("xb") as stream:
            stream.write(payload)
    if action == "replay" and (
        pos != len(payload) or data["inputs_sha256"] != info["inputs_sha256"]
    ):
        raise ValueError("Inputs or reference size differ")
    write_record(output, data)
    print("PASS", data["device"], len(data["results"]), action)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("capture", "replay", "check"):
        cmd = sub.add_parser(action)
        if action != "check":
            cmd.add_argument("folder", type=Path)
        if action != "capture":
            cmd.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.action, getattr(args, "folder", None), getattr(args, "output", None))
