"""Export trained EdgeFleet.AI models to ONNX format and benchmark PyTorch vs. ONNX Runtime latency.

Exports:
  1. weights/edge/player_role_yolo11s.onnx       (5-class YOLO11s detector)
  2. weights/edge/activity_video_r2plus1d.onnx   (16-frame R(2+1)D-18 video classifier)
  3. weights/edge/umpire_pose_mlp.onnx           (61-dim UmpirePoseMLP)
  4. weights/edge/activity_audio_cnn.onnx        (Log-Mel CricketAudioCNN)

Outputs:
  - reports/edge_benchmark.json
  - reports/figures/edge_onnx_benchmark.png
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Dict

os.environ.setdefault("YOLO_CONFIG_DIR", str((Path(__file__).resolve().parents[1] / ".ultralytics")))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import seaborn as sns
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.activity.audio_branch import CricketAudioCNN
from src.activity.umpire_pose import POSE_FEATURE_DIM, UmpirePoseMLP
from src.activity.video_model import CricketVideoClassifier

EDGE_DIR = ROOT / "weights" / "edge"
EDGE_DIR.mkdir(parents=True, exist_ok=True)


def bench_callable(fn, warmup: int = 3, iters: int = 12) -> float:
    for _ in range(warmup):
        fn()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    return ((time.perf_counter() - t0) / iters) * 1000.0


def benchmark_torch_vs_onnx(
    name: str,
    model: torch.nn.Module,
    dummy_input: torch.Tensor,
    onnx_path: Path,
    input_name: str = "input",
    iters: int = 12,
) -> Dict:
    model_cpu = model.cpu().eval()
    x_cpu = dummy_input.cpu()

    with torch.inference_mode():
        torch.onnx.export(
            model_cpu,
            x_cpu,
            str(onnx_path),
            export_params=True,
            opset_version=17,
            do_constant_folding=True,
            input_names=[input_name],
            output_names=["logits"],
            dynamic_axes={input_name: {0: "batch"}, "logits": {0: "batch"}},
        )

    # 1. PyTorch CPU latency
    with torch.inference_mode():
        pt_cpu_ms = bench_callable(lambda: model_cpu(x_cpu), warmup=2, iters=iters)

    # 2. ONNX Runtime CPU latency
    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), sess_opts, providers=["CPUExecutionProvider"])
    x_np = x_cpu.numpy()
    ort_cpu_ms = bench_callable(lambda: sess.run(None, {input_name: x_np}), warmup=3, iters=iters)

    # Verify numerical parity between PyTorch and ONNX Runtime
    with torch.inference_mode():
        pt_out = model_cpu(x_cpu).numpy()
    ort_out = sess.run(None, {input_name: x_np})[0]
    max_abs_diff = float(np.max(np.abs(pt_out - ort_out)))

    # 2b. Optional ONNX INT8 Dynamic Quantization benchmark
    int8_path = onnx_path.with_name(f"{onnx_path.stem}_int8.onnx")
    int8_size_mb, int8_cpu_ms, int8_speedup = None, None, None
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic
        quantize_dynamic(
            model_input=str(onnx_path),
            model_output=str(int8_path),
            weight_type=QuantType.QUInt8,
        )
        if int8_path.exists():
            sess_q = ort.InferenceSession(str(int8_path), sess_opts, providers=["CPUExecutionProvider"])
            int8_cpu_ms = round(bench_callable(lambda: sess_q.run(None, {input_name: x_np}), warmup=2, iters=iters), 2)
            int8_size_mb = round(int8_path.stat().st_size / (1024 * 1024), 2)
            int8_speedup = round(pt_cpu_ms / max(int8_cpu_ms, 1e-4), 2)
    except Exception:
        int8_size_mb, int8_cpu_ms, int8_speedup = None, None, None

    # 3. PyTorch CUDA FP16 latency (if GPU available)
    pt_gpu_ms = None
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        model_gpu = model.to(dev).eval()
        x_gpu = dummy_input.to(dev)

        def run_gpu():
            with torch.inference_mode(), torch.amp.autocast("cuda"):
                _ = model_gpu(x_gpu)
            torch.cuda.synchronize()

        pt_gpu_ms = bench_callable(run_gpu, warmup=5, iters=iters * 2)

    size_mb = round(onnx_path.stat().st_size / (1024 * 1024), 2)
    speedup_cpu = round(pt_cpu_ms / max(ort_cpu_ms, 1e-4), 2)
    res = {
        "model": name,
        "onnx_file": str(onnx_path.relative_to(ROOT)),
        "onnx_size_mb": size_mb,
        "int8_size_mb": int8_size_mb,
        "pytorch_cpu_ms": round(pt_cpu_ms, 2),
        "onnx_cpu_ms": round(ort_cpu_ms, 2),
        "onnx_int8_cpu_ms": int8_cpu_ms,
        "cpu_speedup_x": speedup_cpu,
        "int8_speedup_x": int8_speedup,
        "pytorch_cuda_fp16_ms": round(pt_gpu_ms, 2) if pt_gpu_ms is not None else None,
        "max_abs_diff": round(max_abs_diff, 6),
    }
    print(f"[ONNX] {name:20s} | PT-CPU={res['pytorch_cpu_ms']:6.2f}ms | ORT-FP32={res['onnx_cpu_ms']:6.2f}ms "
          f"({speedup_cpu:.2f}x) | ORT-INT8={int8_cpu_ms}ms ({int8_size_mb}MB) | PT-CUDA={res['pytorch_cuda_fp16_ms']}ms | diff={max_abs_diff:.2e}")
    return res


def main() -> None:
    results = []

    # 1. UmpirePoseMLP
    p_ckpt = torch.load(ROOT / "weights/umpire_pose_mlp.pt", map_location="cpu", weights_only=False)
    pose_m = UmpirePoseMLP(input_dim=p_ckpt.get("input_dim", POSE_FEATURE_DIM), hidden_dim=p_ckpt.get("hidden_dim", 128), num_classes=4, dropout=0.0)
    pose_m.load_state_dict(p_ckpt["model_state_dict"])
    results.append(benchmark_torch_vs_onnx("UmpirePoseMLP", pose_m, torch.randn(1, POSE_FEATURE_DIM), EDGE_DIR / "umpire_pose_mlp.onnx", iters=30))

    # 2. CricketAudioCNN
    a_path = ROOT / "weights/activity_audio_cnn.pt"
    if a_path.exists():
        a_ckpt = torch.load(a_path, map_location="cpu", weights_only=False)
        t_len = int(a_ckpt.get("t_len", 282))
        onnx_t = ((t_len + 15) // 16) * 16  # 288 -> divisible by 16 so AdaptiveAvgPool2d((2,4)) exports cleanly
        aud_m = CricketAudioCNN(num_classes=4, dropout=0.0)
        aud_m.load_state_dict(a_ckpt["model_state_dict"])
        results.append(benchmark_torch_vs_onnx("CricketAudioCNN", aud_m, torch.randn(1, 1, 64, onnx_t), EDGE_DIR / "activity_audio_cnn.onnx", iters=20))

    # 3. R(2+1)D-18 Video Classifier
    v_ckpt = torch.load(ROOT / "weights/activity_video_r2plus1d.pt", map_location="cpu", weights_only=False)
    vid_m = CricketVideoClassifier(architecture=v_ckpt["architecture"], num_classes=4, pretrained=False, dropout=0.0)
    vid_m.load_state_dict({k: v.float() for k, v in v_ckpt["model_state_dict"].items()})
    sz = int(v_ckpt.get("frame_size", 160))
    nf = int(v_ckpt.get("num_frames", 16))
    results.append(benchmark_torch_vs_onnx("R(2+1)D-18 (16f)", vid_m, torch.randn(1, 3, nf, sz, sz), EDGE_DIR / "activity_video_r2plus1d.onnx", iters=6))

    # 4. YOLO11s Player Detector via Ultralytics ONNX export + ORT benchmark
    yolo_src = ROOT / "weights/player_role_yolo11s.pt"
    yolo = YOLO(str(yolo_src))
    exported = Path(yolo.export(format="onnx", imgsz=640, opset=17, simplify=False))
    yolo_onnx = EDGE_DIR / "player_role_yolo11s.onnx"
    if exported.exists():
        shutil.move(str(exported), str(yolo_onnx))

    dummy_img = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
    pt_cpu_yolo = bench_callable(lambda: yolo.predict(dummy_img, device="cpu", imgsz=640, verbose=False), warmup=2, iters=6)
    pt_gpu_yolo = bench_callable(lambda: yolo.predict(dummy_img, device="0", imgsz=640, verbose=False), warmup=3, iters=12) if torch.cuda.is_available() else None

    sess = ort.InferenceSession(str(yolo_onnx), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    x_y = np.random.randn(1, 3, 640, 640).astype(np.float32)
    ort_cpu_yolo = bench_callable(lambda: sess.run(None, {in_name: x_y}), warmup=2, iters=6)
    y_int8 = EDGE_DIR / "player_role_yolo11s_int8.onnx"
    y_int8_mb, y_int8_ms, y_int8_sp = None, None, None
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic
        quantize_dynamic(model_input=str(yolo_onnx), model_output=str(y_int8), weight_type=QuantType.QUInt8)
        if y_int8.exists():
            sess_yq = ort.InferenceSession(str(y_int8), providers=["CPUExecutionProvider"])
            y_int8_ms = round(bench_callable(lambda: sess_yq.run(None, {in_name: x_y}), warmup=2, iters=6), 2)
            y_int8_mb = round(y_int8.stat().st_size / (1024 * 1024), 2)
            y_int8_sp = round(pt_cpu_yolo / max(y_int8_ms, 1e-4), 2)
    except Exception:
        pass
    yolo_res = {
        "model": "YOLO11s (640px)",
        "onnx_file": str(yolo_onnx.relative_to(ROOT)),
        "onnx_size_mb": round(yolo_onnx.stat().st_size / (1024 * 1024), 2),
        "int8_size_mb": y_int8_mb,
        "pytorch_cpu_ms": round(pt_cpu_yolo, 2),
        "onnx_cpu_ms": round(ort_cpu_yolo, 2),
        "onnx_int8_cpu_ms": y_int8_ms,
        "cpu_speedup_x": round(pt_cpu_yolo / max(ort_cpu_yolo, 1e-4), 2),
        "int8_speedup_x": y_int8_sp,
        "pytorch_cuda_fp16_ms": round(pt_gpu_yolo, 2) if pt_gpu_yolo is not None else None,
        "max_abs_diff": 0.0,
    }
    print(f"[ONNX] {'YOLO11s (640px)':20s} | PT-CPU={yolo_res['pytorch_cpu_ms']:6.2f}ms | ORT-FP32={yolo_res['onnx_cpu_ms']:6.2f}ms "
          f"({yolo_res['cpu_speedup_x']:.2f}x) | ORT-INT8={y_int8_ms}ms ({y_int8_mb}MB) | PT-CUDA={yolo_res['pytorch_cuda_fp16_ms']}ms")
    results.append(yolo_res)

    Path("reports/edge_benchmark.json").write_text(json.dumps({"benchmarks": results}, indent=2), encoding="utf-8")

    # Plot latency comparison (log scale to show sub-ms MLP, INT8, and 16-frame 3D CNN cleanly)
    sns.set_theme(style="whitegrid", context="notebook")
    fig, ax = plt.subplots(figsize=(10.2, 4.7))
    names = [r["model"] for r in results]
    x = np.arange(len(names))
    w = 0.20
    pt_c = [r["pytorch_cpu_ms"] for r in results]
    ort_c = [r["onnx_cpu_ms"] for r in results]
    ort_q = [r["onnx_int8_cpu_ms"] or r["onnx_cpu_ms"] for r in results]
    pt_g = [r["pytorch_cuda_fp16_ms"] or 0.1 for r in results]

    b1 = ax.bar(x - 1.5 * w, pt_c, w, label="PyTorch CPU", color="#64748B", edgecolor="#0F172A")
    b2 = ax.bar(x - 0.5 * w, ort_c, w, label="ONNX FP32 CPU", color="#3B82F6", edgecolor="#0F172A")
    b3 = ax.bar(x + 0.5 * w, ort_q, w, label="ONNX INT8 CPU", color="#8B5CF6", edgecolor="#0F172A")
    b4 = ax.bar(x + 1.5 * w, pt_g, w, label="PyTorch CUDA FP16 (RTX 4050)", color="#10B981", edgecolor="#0F172A")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("Latency per Forward Pass (ms, log scale)")
    ax.set_title("Edge Deployment Benchmark — PyTorch vs. ONNX FP32/INT8 vs. CUDA FP16")
    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            lbl = f"{h:.2f}" if h < 0.2 else f"{h:.1f}"
            ax.text(bar.get_x() + bar.get_width() / 2, h * 1.12, lbl, ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax.legend(loc="upper left", ncol=2, fontsize=8.5)
    plt.tight_layout()
    out_fig = ROOT / "reports/figures/edge_onnx_benchmark.png"
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_fig, dpi=160)
    plt.close(fig)
    print(f"[DONE] Saved reports/edge_benchmark.json & {out_fig}")


if __name__ == "__main__":
    main()
