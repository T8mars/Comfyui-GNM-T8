"""Explicit, local Windows bootstrap for GNM Studio. Standard library only."""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import sysconfig
import tempfile
import uuid


ROOT = Path(__file__).resolve().parent
PENDING = ".gnm-setup-pending"
# Corresponding PyPI wheel digests for Windows x64, CPython 3.12. Refresh
# these and requirements-lock.txt together when changing a desktop dependency.
WHEELS = {
    "absl-py==2.5.1": "721200f2f0e9960f2ca9dc3a2a706b201f5f75d812c158f059cbbe29eeafbdb8",
    "ai-edge-litert==2.5.0": "e60b8fbce0cd9b9fa2751500951d14ea0a3f845a4fec8ccaf250ffbc2b66c68c",
    "av==19.1.0": "08f65c244f6101d295d0562d7fccec842322c6835559054408d5a07a47b85bd7",
    "backports-strenum==1.2.8": "fc297cb26971f7d5e15a478a06a78575197f81daea47975771b1aae996dcccf4",
    "chex==0.1.92": "f34989d9bff7954edfab09fba7757e3d62404da34577bff0d253599ec5b4f93d",
    "colorama==0.4.6": "4f1d9991f5acc0ca119f9d443620b77f9d6b33703e51011c16baf57afb285fc6",
    "einops==0.8.2": "54058201ac7087911181bfec4af6091bb59380360f069276601256a76af08193",
    "etils==1.15.0": "b9e7f3d7ab980c564245cd54e2b928e6abcb0521d6042ad3fdb13eea725309f0",
    "flatbuffers==26.12.11": "d66fbef33012bcb895eed8254f91ced8c3d5ef4ed6019ae3fe96195edd53e6b3",
    "fsspec==2026.9.0": "8dd6e646e99ea382bd85f97a45e6b526a442d79423a7dc673f1e2756d05fcb5f",
    "imageio==2.39.0": "e8590eccf59aea1e4667dbf83e700a037e38b8377daf2e7c88cca43c18b49267",
    "immutabledict==4.3.1": "c9facdc0ff30fdb8e35bd16532026cac472a549e182c94fa201b51b25e4bf7bf",
    "importlib-resources==7.1.0": "1bd7b48b4088eddb2cd16382150bb515af0bd2c70128194392725f82ad2c96a1",
    "jax==0.12.2": "5c9eb73a69fc0a5df30f81fa9f1b53e8299148a2fb47ccb22447554097951d1f",
    "jaxlib==0.12.2": "55cb7781ed582f27250e94a96a4271c6c91c8ccf1d63f67bc6cdec9b1f17077a",
    "jaxtyping==0.3.11": "8a4bedc4e3f963fa82df41bd13c7ebc2bad925601eb48614c65798f21329d4e3",
    "llvmlite==0.50.0": "c20595cc3a76e3c85140fdafbf9246c732ddf8e0e646ba2f4e4881f87567300d",
    "ml-dtypes==0.7.0": "0b1d09c91aaa6f38052521d5377cecb1523f50d4aee7783183a955a6544b8ad6",
    "numba==0.68.1": "6d115039768cc2eb3cc99b32355ca507e1bbc653eca5492c83ab6399f218df27",
    "numpy==2.5.5": "919eb420662b0b4ba34889df503f3d5329775b0c1d5f7e5f5af4fba8315b1e30",
    "opencv-python-headless==5.1.0.95": "2fd11ce2e88feb28869ad5762a31546ce0062e7c55c130c425ccd3918a19e4fa",
    "opt-einsum==3.4.0": "69bb92469f86a1565195ece4ac0323943e83477171b91d24c35afe028a90d7cd",
    "optax==0.2.9": "ec037b3975685e2550f9cc4994feda1492162ff9b812a0ea5face18c8fdf2948",
    "packaging==26.4": "81383611a09c1bc0b08b76e0fd5829d7c6824c65b27a6aee339da133f4233ea2",
    "pillow==13.0.0": "ff3fe9eb621fbb9db4c4be33ab946f6bac5f98ab50ca8d3260503653656c961b",
    "protobuf==7.37.1": "95e9203bdda228df098d4edee78602d00d31939189cddebd488e2c3990834cc8",
    "rtree==1.4.1": "efe125f416fd27150197ab8521158662943a40f87acab8028a1aac4ad667a489",
    "scipy==1.18.1": "5e4d44984abc0020154ea81b247adeddcc3ac5527b975ff798bd1ba0adc513c2",
    "threadpoolctl==3.8.0": "f1b49c82704d50f13ffae019c727b0fa4f6791a58f48f06a09c45face1be66da",
    "toolz==1.2.0": "890f820b1cb8152785aaf9386d8707770110809035800985ca65cb24ce1120ef",
    "tqdm==4.70.2": "5420da0446299e28e4ffacbf567e78f76c304202c830ce2d8333284137ec592e",
    "trimesh==5.2.6": "157a7a72b69928e3664e308635e9ab70cd494fa49d6dbaab8882b6d1e65a7ae4",
    "typeguard==2.13.3": "5e3e3be01e887e7eafae5af63d1f36c849aaa94e3a0112097312aabfa16284f1",
    "typing-extensions==4.16.0": "481caa481374e813c1b176ada14e97f1f67a4539ce9cfeb3f350d78d6370c2e8",
    "wadler-lindig==0.1.8": "8671e8c98449ae3f4e4ba720eccd63a502b3983042f8d112b49a9c6be49e8d92",
    "zipp==4.1.2": "b30cb6cd253122169c47de245ca24a86bac2a5d3802ba15bf7ba6414eb9e144d",
}


class SetupError(Exception):
    pass


def locked_packages(lock):
    """Never forward pip directives, URLs or unpinned dependencies."""
    packages = []
    for line in lock.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if not re.fullmatch(r"[a-zA-Z0-9._-]+==[0-9]+(?:\.[0-9]+)*", line):
            raise SetupError("依赖清单含未锁定或不支持的条目，请恢复原版 requirements-lock.txt。")
        name, version = line.split("==")
        name = re.sub(r"[-_.]+", "-", name.lower())
        packages.append(f"{name}=={version}")
    if len(packages) != len(WHEELS) or set(packages) != WHEELS.keys():
        raise SetupError("依赖版本与安装脚本不匹配，请使用同一版本的完整源码。")
    return packages


# The portable runtime stays on 3.12. Program-only installs can instead
# use a 3.10 venv and its separate, fully pinned wheel set.
LOCK_310 = "desktop/requirements-310.txt"
LOCK_310_SHA = "3adf46bf006d781663665bcec7f5c6877670a8f4fc45b41e74c3a954adc6636e"


def wheels310(root):
    path = root / LOCK_310
    local_path(path.parent)
    local_path(path)
    raw = path.read_text("ascii")
    if hashlib.sha256(raw.encode("ascii")).hexdigest() != LOCK_310_SHA:
        raise SetupError("Python 3.10 依赖清单校验失败，请重新解压完整程序包。")
    return dict(row.split(" --hash=sha256:") for row in raw.splitlines())


def existing_pins(root, folder, fallback):
    # A different Python launcher may be first on PATH on a future run.
    # Check the target environment against its own lock, not the launcher's.
    cfg = folder / "pyvenv.cfg"
    local_path(cfg)
    version = re.search(r"(?im)^version(?:_info)?\s*=\s*(\d+\.\d+)\b", cfg.read_text("utf-8"))
    if version and version[1] == "3.10":
        return list(wheels310(root))
    return fallback


def child_env(temp, runtime=None):
    # Keep the parent shell intact. Do not inherit pip targets, extra indexes,
    # a stale activation, or Tcl/Tk settings from an unrelated interpreter.
    skip = {"VIRTUAL_ENV", "CONDA_PREFIX", "TCL_LIBRARY", "TK_LIBRARY", "TCLLIBPATH",
            "__PYVENV_LAUNCHER__", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE"}
    env = {k: v for k, v in os.environ.items()
           if k.upper() not in skip and not k.upper().startswith(("PIP_", "PYTHON"))}
    env.update(PIP_CONFIG_FILE=os.devnull, PIP_DISABLE_PIP_VERSION_CHECK="1",
               PIP_NO_INPUT="1", PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1",
               HF_HUB_DISABLE_TELEMETRY="1", DO_NOT_TRACK="1", HF_HUB_OFFLINE="1",
               OTEL_SDK_DISABLED="true", OPENBLAS_NUM_THREADS="2")
    for key in ("TEMP", "TMP", "TMPDIR", "XDG_CACHE_HOME", "PIP_CACHE_DIR",
                "NUMBA_CACHE_DIR", "HF_HOME", "CUDA_CACHE_PATH", "MPLCONFIGDIR"):
        env[key] = str(temp)
    if runtime:
        env["TCL_LIBRARY"] = str(runtime / "tcl/tcl8.6")
        env["TK_LIBRARY"] = str(runtime / "tcl/tk8.6")
    return env


def execute(python, args, temp, *, runtime=None):
    # No shell, activation script, executable installers or global pip.
    cmd = [str(python), "-I", "-B", "-X", "utf8", *map(str, args)]
    subprocess.run(cmd, env=child_env(temp, runtime), cwd=temp, check=True)


def local_path(path):
    """Existing setup destinations must not redirect writes outside this install."""
    attrs = path.lstat()
    if stat.S_ISLNK(attrs.st_mode) or getattr(attrs, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise SetupError(f"{path.name} 是链接或重解析点，未改动。请在独立目录安装。")


def check_python():
    if (sys.platform != "win32" or sys.implementation.name != "cpython"
            or sys.version_info[:2] not in ((3, 10), (3, 12)) or sysconfig.get_platform() != "win-amd64"):
        raise SetupError("需要 Windows x64 完整版 CPython 3.12 或 3.10，请先安装或选用正确解释器。")
    try:
        import ensurepip
        import tkinter as tk
        import venv
    except (ImportError, RuntimeError, OSError) as exc:
        raise SetupError("当前 Python 缺少 Tcl/Tk、venv 或 ensurepip，请使用完整版 CPython 3.12 或 3.10。") from exc
    try:
        tk.Tcl().eval("info patchlevel")
    except (tk.TclError, RuntimeError, OSError) as exc:
        raise SetupError("当前 Python 的 Tcl/Tk 无法初始化，请检查 Python 安装。") from exc
    return sys.version_info[:2]


PROBE = """
import sys, sysconfig
from pathlib import Path
from importlib.metadata import version
expected = _EXPECTED_PAIR_
if (sys.version_info[:2] != expected or sys.implementation.name != 'cpython'
        or sysconfig.get_platform() != 'win-amd64'
        or Path(sys.prefix).resolve() != Path(sys.argv[1]).resolve()):
    raise SystemExit(f'Python {expected[0]}.{expected[1]} x64 版本或环境路径异常')
if len(sys.argv) > 2:
    if sys.prefix == sys.base_prefix:
        raise SystemExit('未进入独立环境')
    for pin in sys.argv[2:]:
        name, expected = pin.split('==')
        if version(name) != expected:
            raise SystemExit(name + ' 与锁定版本不同')
import tkinter, av, cv2, numpy, scipy
from PIL import ImageTk
from ai_edge_litert import interpreter
tkinter.Tcl().eval('info patchlevel')
if len(sys.argv) > 2:
    import numba, trimesh, rtree, jax, optax
"""


def check_environment(folder, temp, packages=()):
    local_path(folder)
    scripts = folder / "Scripts" if packages else folder
    required = [scripts / "python.exe", scripts / "pythonw.exe"]
    if packages:
        required.append(folder / "pyvenv.cfg")
        if not scripts.is_dir():
            raise SetupError(".venv 缺少 Scripts，已保留原目录。")
        local_path(scripts)
    else:
        required.append(folder / "python312._pth")
    for path in required:
        if not path.is_file():
            raise SetupError(f"{folder.name} 缺少 {path.name}，已保留原目录。")
        local_path(path)
    if packages:
        cfg = required[-1].read_text(encoding="utf-8")
        if not re.search(r"(?im)^include-system-site-packages\s*=\s*false\s*$", cfg):
            raise SetupError("已有 .venv 未隔离系统依赖，已保留原目录。")
    pair = (3, 10) if packages and set(packages) != WHEELS.keys() else (3, 12)
    probe = PROBE.replace("_EXPECTED_PAIR_", repr(pair))
    execute(required[0], ["-c", probe, folder, *packages], temp,
            runtime=None if packages else folder)


def install_args(requirements, wheelhouse):
    source = (["--no-index", "--find-links", wheelhouse.as_uri()] if wheelhouse else
              ["--index-url", "https://pypi.org/simple"])
    return ["-m", "pip", "--isolated", "--disable-pip-version-check", "--no-input",
            "--no-cache-dir", "--quiet", "install", "--only-binary=:all:", "--require-hashes",
            "--no-deps", "--no-compile", "--retries", "2", "--timeout", "30",
            *source, "-r", requirements]


def preserve_failed(folder, identity):
    """Keep even a failed attempt. Only move the directory we just created."""
    try:
        local_path(folder)
        if not os.path.samestat(identity, folder.stat()):
            return
        data = folder.parent / "data"
        data.mkdir(exist_ok=True)
        local_path(data)
        destination = data / ("setup-failed-" + uuid.uuid4().hex)
        if (folder.resolve().parent != folder.parent
                or destination.resolve().parent.parent != folder.parent):
            return
        folder.rename(destination)
        print(f"本次未完成的环境已保留在 data/{destination.name}，可以重新运行安装。")
    except (OSError, SetupError):
        print("未完成的 .venv 已保留。请确认没有安装进程后再移至其他目录。")


def create_environment(root, packages, temp, wheelhouse):
    wheels = WHEELS if set(packages) == WHEELS.keys() else wheels310(root)
    requirements = temp / "locked.txt"
    requirements.write_text("".join(f"{p} --hash=sha256:{wheels[p]}\n" for p in packages),
                            encoding="ascii")
    folder = root / ".venv"
    # Build at its final path. The launchers generated by pip embed absolute paths.
    folder.mkdir()
    identity = folder.stat()
    try:
        marker = folder / PENDING
        marker.touch(exist_ok=False)
        print("1/3  创建独立 Python 环境…", flush=True)
        execute(sys.executable, ["-S", "-m", "venv", "--copies", "--without-pip", folder], temp)
        python = folder / "Scripts/python.exe"
        execute(python, ["-m", "ensurepip", "--default-pip"], temp)
        print("2/3  校验并安装锁定依赖，请稍候…", flush=True)
        execute(python, install_args(requirements, wheelhouse), temp)
        print("3/3  检查依赖和运行环境…", flush=True)
        execute(python, ["-m", "pip", "--isolated", "--disable-pip-version-check", "check"], temp)
        check_environment(folder, temp, packages)
        marker.unlink()
    except BaseException:
        preserve_failed(folder, identity)
        raise


def setup(root, args):
    root = root.resolve()
    runtime, folder = root / "runtime", root / ".venv"
    if os.path.lexists(runtime):
        with tempfile.TemporaryDirectory(dir=root, prefix=".gnm-check-") as temp:
            check_environment(runtime, Path(temp))
        print("自带运行环境可用，无需安装。")
        return
    packages = locked_packages(root / "requirements-lock.txt")
    if os.path.lexists(folder):
        local_path(folder)
        if os.path.lexists(folder / PENDING):
            raise SetupError(".venv 正在安装或上次未完成，已保留。请勿同时运行安装程序。")
        if not (folder / "pyvenv.cfg").is_file():
            raise SetupError(".venv 缺少 pyvenv.cfg，已保留原目录。")
        packages = existing_pins(root, folder, packages)
        with tempfile.TemporaryDirectory(dir=root, prefix=".gnm-check-") as temp:
            check_environment(folder, Path(temp), packages)
        print("已有独立环境通过检查，无需重复安装。")
        return
    if args.check:
        raise SetupError("未找到运行环境，请双击 setup-studio.cmd 安装。")
    if check_python() == (3, 10):
        packages = list(wheels310(root))
        print("已选择 Python 3.10 x64 独立环境。")
    wheelhouse = args.wheelhouse
    if wheelhouse:
        if str(wheelhouse).startswith(("\\\\", "//")):
            raise SetupError("离线安装仅接受本地 wheel 目录。")
        wheelhouse = wheelhouse.resolve(strict=True)
        if not wheelhouse.is_dir() or wheelhouse.drive.startswith("\\\\"):
            raise SetupError("请选择本地 wheel 目录。")
        source = "本地 wheel 目录，禁止联网"
    else:
        source = "PyPI 官方源"
    print(f"将在程序目录新建 .venv，安装 {len(packages)} 个锁定版本的依赖并校验 SHA-256。")
    print(f"来源为{source}。不改系统或 ComfyUI 环境，不下载模型。", flush=True)
    if not args.yes and input("确认安装？输入 Y 继续，直接回车取消 > ").strip().lower() not in {"y", "yes"}:
        raise SetupError("已取消，未安装。")
    with tempfile.TemporaryDirectory(dir=root, prefix=".gnm-install-") as temp:
        create_environment(root, packages, Path(temp), wheelhouse)
    print("依赖已安装并通过检查。请保留安装时使用的 Python 和程序目录。")


def instructions(root):
    ffmpeg = root / "bin/ffmpeg.exe"
    if not ffmpeg.is_file() and not shutil.which("ffmpeg.exe"):
        print("视频导出需另备 FFmpeg，请放在 bin/ffmpeg.exe 或加入 PATH。")
    else:
        print("已找到 FFmpeg。")
    print("模型在启动后另行设置。可选加速及精渲组件不由本脚本安装。")
    print("请双击 GNM-Studio.exe 启动。")


def main(argv=None):
    parser = argparse.ArgumentParser(description="GNM Studio 首次安装与本地检查")
    parser.add_argument("--check", action="store_true", help="只检查已有环境")
    parser.add_argument("--yes", action="store_true", help="明确同意安装锁定依赖，跳过询问")
    parser.add_argument("--wheelhouse", type=Path, help="仅使用此目录中的本地 wheel，不访问 PyPI")
    args = parser.parse_args(argv)
    try:
        setup(ROOT, args)
        instructions(ROOT)
    except (KeyboardInterrupt, EOFError):
        print("\n已取消。")
        return 2
    except subprocess.CalledProcessError as exc:
        print(f"依赖安装或环境检查失败（退出码 {exc.returncode}）。请检查上方提示。")
        return 1
    except (OSError, ValueError, SetupError) as exc:
        print(f"未完成。{exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
