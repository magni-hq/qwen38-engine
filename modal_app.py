"""Run the engine on a rented RTX PRO 6000 through Modal.

    modal run modal_app.py             # 256 websites, saved to websites/
    modal serve modal_app.py           # the server, at the address Modal prints
"""
import io
import subprocess
import tarfile
import time
import urllib.request
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
app = modal.App("qwen38-engine")
weights = modal.Volume.from_name("qwen38-engine-weights", create_if_missing=True)
image = (modal.Image.from_registry("vllm/vllm-openai:v0.35.0", add_python=None).entrypoint([])
         .dockerfile_commands(['RUN ln -sf "$(command -v python3)" /usr/local/bin/python || true'])
         .env({"HF_HOME": "/weights", "PYTHONUNBUFFERED": "1", "Q38E_SO": "/opt/q38e/libq38e.so", "PYTHONPATH": "/opt/engine"})
         .add_local_dir(HERE / "q38e", "/opt/engine/q38e", copy=True, ignore=["__pycache__"])
         .run_commands("python3 /opt/engine/q38e/ops.py")
         .add_local_dir(HERE / "examples", "/opt/engine/examples"))
GPU = {"image": image, "gpu": "RTX-PRO-6000", "volumes": {"/weights": weights}, "timeout": 3600}


def start(host: str = "127.0.0.1") -> subprocess.Popen:
    p = subprocess.Popen(["python3", "-m", "q38e.serve", "--host", host, "--port", "8000"], cwd="/opt/engine")
    while True:
        try:
            urllib.request.urlopen("http://127.0.0.1:8000/v1/models", timeout=5)
            return p
        except OSError:
            if p.poll() is not None:
                raise RuntimeError("the server did not start") from None
            time.sleep(1)


@app.function(**GPU)
def websites() -> bytes:
    start()
    subprocess.run(["python3", "/opt/engine/examples/websites.py", "--out", "/tmp/websites"], check=True)
    f = io.BytesIO()
    with tarfile.open(fileobj=f, mode="w:gz") as t:
        t.add("/tmp/websites", "websites")
    return f.getvalue()


@app.function(**GPU)
@modal.concurrent(max_inputs=256)
@modal.web_server(8000, startup_timeout=1800)
def serve():
    start("0.0.0.0")


@app.local_entrypoint()
def main():
    with tarfile.open(fileobj=io.BytesIO(websites.remote())) as t:
        t.extractall(HERE)
    print("open websites/index.html")
