"""Offline Windows x64 rebuild of the optional GNM Alembic writer.

Use the two pinned upstream source archives documented in desktop/Blender_GNM.md.
Nothing is fetched, installed system-wide or replaced in the source tree.
"""
from __future__ import annotations

import argparse
import ctypes
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "desktop" / "alembic"
SOURCES = {
    "Imath-3.2.3": ("e10c12b3f21f45bf08e09d4215d9c7691368d747beebd840de0b6fefed2df9f8",
                    "LICENSE.md", "LICENSE-Imath.md"),
    "alembic-1.8.13": ("cbef011ec3db5f5a003bde073660a34f245178a235d2c459d1bc302c1553eea7",
                        "LICENSE.txt", "LICENSE-Alembic.txt"),
}


def _stream_sha256(stream):
    digest = sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
    return digest


def digest(path):
    with path.open("rb") as fp:
        return _stream_sha256(fp).hexdigest()


def unpack(folder, sources):
    for name, (expected, notice, local) in SOURCES.items():
        archive = sources / (name+".tar.gz")
        if digest(archive) != expected:
            raise ValueError("Unexpected source digest: "+archive.name)
        with tarfile.open(archive, "r:gz") as src:
            for entry in src:
                if not (entry.isfile() or entry.isdir()) or not entry.name.startswith(name+"/") and entry.name != name:
                    raise ValueError("Unexpected archive member: "+entry.name)
                src.extract(entry, folder, filter="data")
        if digest(folder/name/notice) != digest(SRC/local):
            raise ValueError("Upstream license file changed: "+notice)


def environment(scratch):
    env = os.environ.copy()
    env.update(TEMP=str(scratch), TMP=str(scratch), TMPDIR=str(scratch), VSCMD_SKIP_SENDTELEMETRY="1",
               VS_TELEMETRY_OPTIN="0", DOTNET_CLI_TELEMETRY_OPTOUT="1", VSLANG="1033")
    home = Path(os.environ["ProgramFiles"])/"Microsoft Visual Studio"/"2022"
    vcvars = next(home.glob("*/VC/Auxiliary/Build/vcvars64.bat"), None)
    if vcvars is not None:
        text = subprocess.check_output(f'call "{vcvars}" >nul && set', shell=True, env=env, cwd=scratch)
        for line in text.decode("mbcs", errors="replace").splitlines():
            key, sep, value = line.partition("=")
            if sep and key.upper() in ("PATH", "INCLUDE", "LIB", "LIBPATH", "VCTOOLSINSTALLDIR", "WINDOWSSDKDIR"):
                env[key.upper()] = value
        tools = vcvars.parents[3]/"Common7/IDE/CommonExtensions/Microsoft/CMake"
        env["PATH"] = os.pathsep.join([str(tools/"CMake/bin"), str(tools/"Ninja"), env["PATH"]])
    required = [shutil.which(cmd, path=env["PATH"]) for cmd in ("cl", "cmake", "ninja")]
    if not all(required) or not env.get("INCLUDE") or not env.get("LIB"):
        raise RuntimeError("Use VS 2022 x64 Native Tools with CMake >= 3.29 and Ninja")
    return env, required


def compile_dll(scratch, workers):
    env, (cc, cmake, ninja) = environment(scratch)
    prefix = scratch/"sdk"
    common = ["-G", "Ninja", "-DCMAKE_MAKE_PROGRAM="+Path(ninja).as_posix(),
              "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_INSTALL_PREFIX="+prefix.as_posix(),
              "-DCMAKE_POLICY_DEFAULT_CMP0091=NEW", "-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded",
              "-DCMAKE_CXX_STANDARD=17", "-DBUILD_SHARED_LIBS=OFF", "-DBUILD_TESTING=OFF",
              "-DFETCHCONTENT_FULLY_DISCONNECTED=ON"]
    for folder, flags in (
        ("Imath-3.2.3", ["-DPYTHON=OFF", "-DPYBIND11=OFF", "-DIMATH_INSTALL_SYM_LINK=OFF",
                        "-DIMATH_INSTALL_PKG_CONFIG=OFF"]),
        ("alembic-1.8.13", ["-DUSE_BINARIES=OFF", "-DUSE_TESTS=OFF", "-DALEMBIC_SHARED_LIBS=OFF",
                           "-DCMAKE_PREFIX_PATH="+prefix.as_posix(),
                           "-DImath_DIR="+(prefix/"lib/cmake/Imath").as_posix()]),
    ):
        build = scratch / (folder+"-build")
        subprocess.run([cmake, "-S", scratch/folder, "-B", build, *common, *flags],
                       check=True, env=env, cwd=scratch)
        subprocess.run([cmake, "--build", build, "--parallel", str(workers), "--target", "install"],
                       check=True, env=env, cwd=scratch)

    target = scratch/"gnm_alembic.dll"
    subprocess.run([cc, "/nologo", "/O2", "/MT", "/EHsc", "/std:c++17", "/DNDEBUG", "/utf-8",
                    "/bigobj", "/LD", "/W3", "/DPLATFORM=WINDOWS", "/DPLATFORM_WINDOWS",
                    "/I"+str(prefix/"include"), "/I"+str(prefix/"include/Imath"), SRC/"writer.cpp",
                    prefix/"lib/Alembic.lib", prefix/"lib/Imath-3_2.lib", "/link", "/OPT:REF", "/OPT:ICF",
                    "/Brepro", "/OUT:"+str(target)], check=True, env=env, cwd=scratch)
    dll = target.read_bytes().lower()
    for path in [str(scratch), str(ROOT), os.environ.get("USERPROFILE")]:
        if path and any(s.lower().encode(encoding) in dll for s in (path, path.replace("\\", "/"))
                        for encoding in ("utf8", "utf-16le")):
            raise ValueError("Unexpected build path in output")
    return target


def build(sources, output, workers):
    if os.name != "nt" or ctypes.sizeof(ctypes.c_void_p) != 8:
        raise RuntimeError("Windows x64 build required")
    if output.exists():
        raise FileExistsError("Select an unused output directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="abc-", dir=output.parent) as tmp:
        scratch = Path(tmp)
        unpack(scratch, sources)
        dll = compile_dll(scratch, workers)
        publish = scratch/"publisher"
        publish.mkdir()
        for _, _, name in SOURCES.values():
            shutil.copyfile(SRC/name, publish/name)
        shutil.copyfile(SRC/"writer.cpp", publish/"writer.cpp")
        shutil.move(dll, publish/dll.name)
        spec = dict(abi=1, sha256=digest(publish/dll.name), alembic="1.8.13", imath="3.2.3")
        (publish/"runtime.json").write_text(json.dumps(spec, indent=2)+"\n", "ascii", newline="\n")
        # Load in a separate process so the DLL lock is released before publication.
        probe = (
            "import sys, pathlib; sys.path.insert(0,sys.argv[1]);"
            "from desktop import alembic_export as a; a._DIR=pathlib.Path(sys.argv[2]);"
            "print('round trip samples',a.self_test(a._DIR.parent))"
        )
        subprocess.run([sys.executable, "-I", "-B", "-X", "utf8", "-c", probe, ROOT, publish],
                       check=True, cwd=scratch)
        publish.rename(output)
        print("GNM Alembic writer verified", spec["sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, required=True, help="Local directory with upstream archives")
    parser.add_argument("--output", type=Path, required=True, help="New directory for the checked component")
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    if not 1 <= args.jobs <= 64:
        parser.error("--jobs must be 1..64")
    build(args.archives.resolve(), args.output.resolve(), args.jobs)
