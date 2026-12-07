"""Provider-neutral Tiered Runtime Kernel Synthesizer assets (IR + LLVM ORC)."""
from pathlib import Path
import platform
import shutil
import subprocess


def runtime_dir() -> Path:
    """Return the directory containing `cj_ir.h`, `cj_llvm_orc.h`, and `cj_llvm_orc.c`."""
    return Path(__file__).resolve().parent


def runtime_include_dir() -> Path:
    """Return the C include directory for the shared CrossJIT runtime headers."""
    return runtime_dir()


def llvm_orc_source_path() -> Path:
    """Return the path to the shared Tier-B LLVM ORC compiler source (`cj_llvm_orc.c`)."""
    return runtime_dir() / 'cj_llvm_orc.c'


def shared_library_name() -> str:
    """Return the platform shared-library filename for `libcrossjit_llvm`."""
    if platform.system() == 'Darwin':
        return 'libcrossjit_llvm.dylib'
    return 'libcrossjit_llvm.so'


def build_llvm_orc_library(
    output_dir: str | Path,
    *,
    llvm_config: str | None = None,
    cc: str | None = None,
) -> Path:
    """Compile the shared `libcrossjit_llvm` Tier-B ORC JIT library into `output_dir`."""
    llvm_cfg = llvm_config or shutil.which('llvm-config')
    if not llvm_cfg:
        raise FileNotFoundError('llvm-config not found in PATH; pass llvm_config explicitly')
    compiler = cc or shutil.which('clang') or shutil.which('cc')
    if not compiler:
        raise FileNotFoundError('C compiler (clang/cc) not found in PATH')

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / shared_library_name()

    cflags = subprocess.check_output([llvm_cfg, '--cflags'], text=True).split()
    ldflags = subprocess.check_output([llvm_cfg, '--ldflags'], text=True).split()
    libdir = subprocess.check_output([llvm_cfg, '--libdir'], text=True).strip()

    cmd = [
        compiler,
        '-O3',
        '-fPIC',
        '-shared',
        f'-I{runtime_include_dir()}',
        *cflags,
        str(llvm_orc_source_path()),
        '-o',
        str(out_path),
        *ldflags,
        '-lLLVM',
        f'-Wl,-rpath,{libdir}',
    ]
    subprocess.check_call(cmd)
    return out_path


__all__ = [
    'build_llvm_orc_library',
    'llvm_orc_source_path',
    'runtime_dir',
    'runtime_include_dir',
    'shared_library_name',
]
