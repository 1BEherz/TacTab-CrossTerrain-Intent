#!/usr/bin/env bash
# Round 3 offline LLM package: read-only server information.
#
#   bash collect_info.sh            # writes ./r3_server_info_<host>_<UTC>.txt and prints its SHA-256
#   bash collect_info.sh -          # stdout only
#
# Reads system state only: no sudo, no installs, no writes besides the one output file, no GPU compute.
set -u

if [ "${1:-}" != "-" ] && [ -z "${R3_INFO_CHILD:-}" ]; then
  out="${1:-./r3_server_info_$(hostname 2>/dev/null || echo host)_$(date -u +%Y%m%dT%H%M%SZ).txt}"
  R3_INFO_CHILD=1 bash "$0" - > "$out" 2>&1
  echo "written: $out"
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$out"; fi
  echo "COLLECT_INFO_DONE"
  exit 0
fi

have() { command -v "$1" >/dev/null 2>&1; }
t() { if have timeout; then timeout "$@"; else shift; "$@"; fi; }
section() { printf '\n=== %s ===\n' "$1"; }

section "meta"
echo "script: round3 collect_info v1.1"
echo "local_time: $(date -Is 2>/dev/null || date)"
echo "utc_time: $(date -u -Is 2>/dev/null || date -u)"
echo "hostname: $(hostname 2>/dev/null)"
echo "user: $(id 2>/dev/null)"
echo "home: $HOME"
echo "cwd: $(pwd)"
uptime 2>/dev/null

section "os"
uname -a
[ -r /etc/os-release ] && cat /etc/os-release
have lsb_release && lsb_release -a 2>/dev/null

section "glibc"
ldd --version 2>&1 | head -n 1
getconf GNU_LIBC_VERSION 2>/dev/null

section "nvidia_driver_and_gpus"
if have nvidia-smi; then
  nvidia-smi
  echo "--- query"
  nvidia-smi --query-gpu=index,name,uuid,pci.bus_id,memory.total,memory.used,utilization.gpu,temperature.gpu,power.limit,compute_cap,driver_version,vbios_version --format=csv
  echo "gpu_count: $(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)"
  echo "--- topology"
  nvidia-smi topo -m 2>&1
  echo "--- compute processes"
  nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv 2>&1
else
  echo "nvidia-smi: NOT_FOUND"
fi

section "cuda_toolkit"
if have nvcc; then command -v nvcc; nvcc --version; else echo "nvcc: NOT_FOUND"; fi
for f in /usr/local/cuda/version.json /usr/local/cuda/version.txt; do [ -r "$f" ] && { echo "$f:"; head -c 2000 "$f"; echo; }; done
ls -d /usr/local/cuda* 2>/dev/null

section "python"
for p in python3 python python3.10 python3.11 python3.12; do
  if have "$p"; then
    echo "$p -> $(command -v "$p"): $("$p" --version 2>&1)"
  fi
done
if have python3; then
  for m in venv ensurepip pip; do
    if python3 -c "import $m" >/dev/null 2>&1; then echo "python3 module $m: OK"; else echo "python3 module $m: MISSING"; fi
  done
  python3 -m pip --version 2>&1
fi

section "existing_python_packages (system python3)"
if have python3; then
python3 - <<'PY' 2>&1
import importlib.util
for name in ("torch", "transformers", "peft", "accelerate", "vllm", "numpy"):
    if importlib.util.find_spec(name) is None:
        print(f"{name}: NOT_INSTALLED")
    else:
        try:
            m = __import__(name)
            print(f"{name}: {getattr(m, '__version__', 'UNKNOWN')}")
        except Exception as e:
            print(f"{name}: IMPORT_ERROR {type(e).__name__}")
PY
fi

section "docker_and_containers"
if have docker; then
  docker --version 2>&1
  echo "--- docker info (runtimes, root dir, server version)"
  t 15 docker info --format 'server={{.ServerVersion}} runtimes={{json .Runtimes}} default_runtime={{.DefaultRuntime}} root={{.DockerRootDir}}' 2>&1
  echo "groups: $(id -nG 2>/dev/null)"
else
  echo "docker: NOT_FOUND"
fi
for c in nvidia-ctk nvidia-container-cli podman apptainer singularity; do
  if have "$c"; then echo "$c: $($c --version 2>&1 | head -n 1)"; else echo "$c: NOT_FOUND"; fi
done

section "conda"
if have conda; then
  echo "conda: $(command -v conda) $(conda --version 2>&1)"
  t 30 conda env list 2>&1
else
  echo "conda: NOT_FOUND on PATH"
fi
for d in "$HOME/miniconda3" "$HOME/anaconda3" "$HOME/miniforge3" /opt/conda /opt/miniconda3 /opt/anaconda3; do
  [ -x "$d/bin/conda" ] && echo "conda install found: $d"
done

section "disk"
df -hT 2>/dev/null
echo "--- key paths"
df -h "$HOME" /tmp /dev/shm "$(pwd)" 2>/dev/null
echo "--- inodes"
df -i "$HOME" 2>/dev/null

section "cpu"
nproc 2>/dev/null
lscpu 2>/dev/null | grep -E '^(Architecture|CPU\(s\)|Model name|Socket|Core|Thread|NUMA node\(s\)|L3 cache)'
echo "avx2: $(grep -c -m1 -w avx2 /proc/cpuinfo 2>/dev/null) avx512f: $(grep -c -m1 -w avx512f /proc/cpuinfo 2>/dev/null)"

section "memory"
free -h 2>/dev/null
grep -E '^(MemTotal|MemAvailable|SwapTotal|HugePages_Total)' /proc/meminfo 2>/dev/null

section "limits"
ulimit -a 2>&1

section "tools"
for c in tar sha256sum gzip pigz zstd rsync nohup tmux screen setsid flock; do
  if have "$c"; then echo "$c: $(command -v "$c")"; else echo "$c: NOT_FOUND"; fi
done
tar --version 2>&1 | head -n 1

section "outbound_network_probe (5 s each)"
for url in https://pypi.org https://huggingface.co https://download.pytorch.org; do
  if have curl; then
    code=$(curl -I -L --max-time 5 -s -o /dev/null -w '%{http_code}' "$url" 2>/dev/null); rc=$?
    echo "$url: HTTP_$code curl_exit=$rc"
  else
    echo "$url: curl_NOT_FOUND"
  fi
done

section "nvidia_smi_full (appendix)"
have nvidia-smi && nvidia-smi -q 2>&1

section "end"
echo "COLLECT_INFO_SECTIONS_DONE"
