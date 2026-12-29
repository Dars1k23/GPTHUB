"""Publish the last completed sample atomically to the node_exporter textfile collector."""
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from urllib.request import ProxyHandler, build_opener


DIRECTORY = Path("/var/lib/gpthub-metrics")
HTTP = build_opener(ProxyHandler({}))
GPU_FIELDS = (
    ("utilization.gpu", "utilization_percent", 1),
    ("utilization.memory", "memory_controller_percent", 1),
    ("memory.used", "memory_used_bytes", 1024**2),
    ("memory.total", "memory_total_bytes", 1024**2),
    ("temperature.gpu", "temperature_celsius", 1),
    ("power.draw", "power_watts", 1),
    ("power.limit", "power_limit_watts", 1),
    ("fan.speed", "fan_percent", 1),
    ("clocks.current.graphics", "graphics_clock_hertz", 10**6),
    ("clocks.current.memory", "memory_clock_hertz", 10**6),
)


def escape(value):
    return str(value).replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def metric(metric_name, value, **labels):
    tags = ",".join(f'{key}="{escape(val)}"' for key, val in labels.items())
    return f"gpthub_{metric_name}" + ("{" + tags + "}" if tags else "") + f" {value}"


def gpu():
    fields = ["index", "name", "pstate", *(field[0] for field in GPU_FIELDS)]
    result = subprocess.run(
        ["/usr/bin/nvidia-smi", "--query-gpu=" + ",".join(fields), "--format=csv,noheader,nounits"],
        text=True, capture_output=True, timeout=4, check=True,
    )
    rows = list(csv.reader(result.stdout.splitlines(), skipinitialspace=True))
    if not rows:
        raise ValueError("No GPU found")
    for index, name, state, *values in rows:
        labels = {"gpu": index, "name": name}
        yield metric("gpu_info", 1, **labels, pstate=state)
        for (_, key, multiplier), value in zip(GPU_FIELDS, values, strict=True):
            try:
                number = float(value)
            except ValueError:
                continue  # Some sensors are unavailable on consumer GPUs.
            if math.isfinite(number):
                yield metric("gpu_" + key, number * multiplier, **labels)


def get_json(url):
    with HTTP.open(url, timeout=2) as response:
        return json.load(response)


def ollama():
    models = get_json("http://127.0.0.1:11434/api/ps")["models"]
    yield metric("ollama_models_loaded", len(models))
    for model in models:
        name = model["name"]
        size = int(model["size"])
        vram = int(model["size_vram"])
        yield metric("ollama_model_bytes", size, model=name)
        yield metric("ollama_model_vram_bytes", vram, model=name)
        yield metric("ollama_model_ram_bytes", max(0, size - vram), model=name)
        if "context_length" in model:
            yield metric("ollama_model_context_tokens", int(model["context_length"]), model=name)


def nextcloud():
    status = get_json("http://127.0.0.1:8080/status.php")
    yield metric("nextcloud_ready", int(status["installed"] and not status["maintenance"]
                                        and not status["needsDbUpgrade"]))


def cgroup():
    root = Path("/sys/fs/cgroup/system.slice/ollama.service")
    cpu = dict(line.split() for line in (root / "cpu.stat").read_text().splitlines())
    mem = dict(line.split() for line in (root / "memory.stat").read_text().splitlines())
    yield metric("ollama_cpu_seconds_total", int(cpu["usage_usec"]) / 1e6)
    yield metric("ollama_memory_bytes", int((root / "memory.current").read_text()))
    yield metric("ollama_anon_bytes", int(mem["anon"]))
    yield metric("ollama_file_cache_bytes", int(mem["file"]))
    yield metric("ollama_swap_bytes", int((root / "memory.swap.current").read_text()))
    yield metric("ollama_tasks", int((root / "pids.current").read_text()))


def main():
    lines = []
    for name, collect in (("gpu", gpu), ("ollama", ollama), ("ollama_cgroup", cgroup),
                          ("nextcloud", nextcloud)):
        start = time.monotonic()
        try:
            lines.extend(list(collect()))
            ok = 1
        except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as error:
            print(f"{name}: {error}", file=sys.stderr)
            ok = 0
        lines.append(metric("collector_success", ok, collector=name))
        lines.append(metric("collector_duration_seconds", time.monotonic() - start, collector=name))
    lines.append(metric("metrics_timestamp_seconds", int(time.time())))
    with tempfile.NamedTemporaryFile("w", dir=DIRECTORY, delete=False) as tmp:
        tmp.write("\n".join(lines) + "\n")
    os.replace(tmp.name, DIRECTORY / "gpthub.prom")


if __name__ == "__main__":
    main()
