"""Build the three native audio kernels for Windows x86-64."""
from pathlib import Path
import re
import shutil
import subprocess

ROOT = Path(__file__).resolve().parent


def build():
    gcc = shutil.which("gcc")
    if not gcc:
        raise SystemExit("Install MinGW-w64 and add its bin directory to PATH.")
    objdump = Path(gcc).with_name("objdump.exe")
    for name in ("mathkern", "routes", "pulse_kernels"):
        source = ROOT / "native" / (name + ".c")
        dll = ROOT / "acoustics" / "lib" / (name + ".dll")
        flags = [
            "-std=c11", "-m64", "-march=x86-64", "-mtune=generic", "-O3",
            "-fno-fast-math", "-ffp-contract=off", "-Wall", "-Wextra",
            "-shared", "-static-libgcc", "-s", "-Wl,--no-insert-timestamp",
        ]
        if name == "pulse_kernels":
            flags += ["-fno-builtin-exp", "-fno-builtin-log"]
        else:
            flags.append("-fno-math-errno")
        subprocess.run([gcc, *flags, "-o", dll, source], check=True)
        detail = subprocess.check_output([objdump, "-p", dll], text=True, errors="replace")
        deps = re.findall(r"DLL Name:\s*(\S+)", detail)
        if "pei-x86-64" not in detail or not deps or any(
            not re.fullmatch(r"(kernel32|msvcrt|api-ms-win-crt-[-a-z0-9]+)\.dll", x.lower())
            for x in deps
        ):
            raise RuntimeError(f"Unexpected dependency in {dll.name}: {deps}")
        if name == "mathkern":
            shutil.copyfile(dll, ROOT / "phrase" / "lib" / dll.name)
        print(dll.name, dll.stat().st_size)


if __name__ == "__main__":
    build()
