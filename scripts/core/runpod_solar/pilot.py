"""Run only the frozen E3b-SOLAR technical pilot in a separate CUDA output tree."""
import argparse
import gc
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[2]
sys.path[:0] = [str(LAB), str(HERE.parent)]
from device_stream import DeviceStream, use_fp32


def selftest(device):
    from atlas import decomp_pron as dp
    from atlas.decomp_pron_llama import StreamL
    from mini_model_check_e3 import tiny_cfg
    from transformers import LlamaForCausalLM

    torch.set_num_threads(2)
    torch.manual_seed(7)
    rows = [{"ids": ids, "pos_id": 5, "neg_id": 7}
            for ids in ([1, 2, 3], [1, 4, 9], [1, 5, 6, 7])]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        LlamaForCausalLM(tiny_cfg(3)).eval().save_pretrained(path)
        streams = [StreamL(path), DeviceStream(path, device)]
        outputs = []
        for i, stream in enumerate(streams):
            cache = dp.base_pass(stream, rows, [0, 1, 2], {0: [], 1: [], 2: []},
                                 dict(n_ctrl=0, _key="tiny", _model="tiny"), path / f"cache_{i}.pt")
            weight = stream.W.get("model.layers.0.mlp.down_proj.weight")
            cache["wcols"][0] = {0: weight[:, 0]}
            variants = [("edit", [(0, 1.0)], False), ("sham", [(0, 0.0)], False)]
            margins, _ = dp.run_group(stream, cache, rows, 0, variants, 16, 2e-3)
            outputs.append((cache["margin_base"].numpy(), margins.numpy()))
        for expected, actual in zip(*outputs, strict=True):
            np.testing.assert_allclose(expected, actual, rtol=2e-4, atol=2e-5)
        np.testing.assert_allclose(outputs[1][0], outputs[1][1][1], rtol=2e-4, atol=2e-5)
        assert np.max(abs(outputs[1][1][0] - outputs[1][0])) > 1e-6
    print(f"Tiny FP32 {device} parity, nonzero intervention, sham PASS")


def pilot(out):
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    if out.exists():
        raise SystemExit("Choose a new pilot output path")
    os.environ.pop("E3_TEST_CFG", None)
    os.environ.pop("E3_DRY", None)
    os.environ["E3S_OUT"] = str(out)
    os.environ["ATLAS_WEIGHTS_NOMMAP"] = "1"
    os.environ["STREAM_CHUNK_ROWS"] = "1536"
    os.environ["ATLAS_THREADS"] = "3"
    os.environ["HF_HUB_OFFLINE"] = "1"
    import run_e3b_solar as solar

    selftest("cuda")
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    runner = solar.install()
    loaded = {}

    def stream(model):
        if model not in loaded:
            loaded.clear()
            runner._WD.clear()
            gc.collect()
            torch.cuda.empty_cache()
            loaded[model] = DeviceStream(runner.MODEL_DIR[model], "cuda")
        return loaded[model]

    runner.stream = stream
    try:
        solar.main(runner, "pilot")
    finally:
        if out.is_dir():
            runner.jdump(out / "cuda_environment.json", dict(
                torch=torch.__version__, cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(), tf32=False, chunk_rows=1536,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--selftest", choices=["cpu", "cuda"])
    mode.add_argument("--pilot-out", type=Path)
    args = parser.parse_args()
    use_fp32(args.selftest or "cuda")
    if args.selftest:
        selftest(args.selftest)
    else:
        pilot(args.pilot_out.resolve())
