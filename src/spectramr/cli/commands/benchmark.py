"""``spectramr benchmark``."""

import argparse
import logging

from spectramr.cli.commands._shared import _resolve_device

logger = logging.getLogger(__name__)


def benchmark(args: argparse.Namespace) -> int:
    """Run benchmarks on standard datasets.

    Benchmarking is a heavy pipeline: a CPU "benchmark" measures nothing anyone
    wants to know, so no-accelerator RAISES instead of quietly producing numbers
    off the wrong device (which would then be compared against GPU baselines).
    """
    import time

    import torch

    from spectramr.core.device_backend import backend_for, memory_backend

    logger.info(f"Running benchmark suite: {args.suite}")

    results = {}
    device = _resolve_device(getattr(args, "device", None), pipeline="benchmark")

    if args.suite in ["standard", "all"]:
        # Standard quality metrics benchmark
        logger.info("Running standard quality benchmarks...")
        from spectramr.core.metrics.evaluation_metrics import NMSE, PSNR, SSIM

        # Synthetic benchmark with random tensors
        x = torch.randn(10, 1, 256, 256, device=device)
        y = x + torch.randn_like(x) * 0.1

        ssim = SSIM()(x, y).item()
        psnr = PSNR()(x, y).item()
        nmse = NMSE()(x, y).item()

        results["ssim"] = ssim
        results["psnr"] = psnr
        results["nmse"] = nmse
        logger.info(f"  SSIM: {ssim:.4f}, PSNR: {psnr:.2f} dB, NMSE: {nmse:.6f}")

    if args.suite in ["throughput", "all"]:
        # Throughput benchmark
        logger.info("Running throughput benchmark...")
        x = torch.randn(1, 1, 256, 256, device=device)

        backend = backend_for(device)
        start = time.perf_counter()
        for _ in range(100):
            _ = x * 2 + 1  # Simple operation
            backend.synchronize()
        elapsed = time.perf_counter() - start

        results["throughput_ops_per_sec"] = 100 / elapsed
        logger.info(f"  Throughput: {100 / elapsed:.2f} ops/sec")

    if args.suite in ["memory", "all"]:
        # Memory benchmark
        logger.info("Running memory benchmark...")
        backend = memory_backend(device)
        if backend is not None:
            backend.reset_peak_memory_stats(device)
            x = torch.randn(32, 64, 256, 256, device=device)
            peak_mb = backend.max_memory_allocated(device) / 1024**2
            results["peak_memory_mb"] = peak_mb
            logger.info(f"  Peak GPU Memory: {peak_mb:.2f} MB")
            del x
        else:
            logger.info("  (GPU not available, skipping memory benchmark)")

    logger.info(f"\nBenchmark complete. Results: {results}")
    return 0


def attach_subparsers(subparsers: argparse._SubParsersAction) -> None:
    # Benchmark command
    bench_parser = subparsers.add_parser("benchmark", help="Run benchmarks")
    bench_parser.add_argument(
        "--suite",
        "-s",
        choices=["standard", "memory", "throughput", "all"],
        default="standard",
        help="Benchmark suite to run",
    )
    bench_parser.add_argument(
        "--device",
        "-d",
        default=None,
        help=(
            "Device: auto (default) | cuda | cuda:<idx> | cpu. Benchmarking is a "
            "heavy pipeline — with no accelerator this RAISES rather than "
            "silently timing CPU kernels against GPU baselines. Pass `cpu` to "
            "deliberately benchmark on CPU."
        ),
    )
    bench_parser.set_defaults(func=benchmark)
