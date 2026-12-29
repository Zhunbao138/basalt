"""Anonymous NVFP4 scratch, bounded per tensor rank."""
from contextlib import contextmanager, ExitStack
from pathlib import Path
import os


@contextmanager
def kv_files(args, env):
    source = os.environ if env is None else env
    if "--kv-disk" not in args or not source.get("BKV_REQUIRED_SLOTS"):
        yield {"env": env}
        return
    if source.get("KV_ENDPOINT", "tmpfile") != "tmpfile":
        raise OSError("Expected a disk-backed local engine using anonymous files")
    mount = Path(args[args.index("--kv-disk") + 1]).resolve(strict=True)
    if not mount.is_dir():
        raise OSError("KV scratch must be an existing filesystem directory")
    extra = source.get("BKV_WIDE", "0")
    if extra not in {str(i) for i in range(16)}:
        raise OSError("Invalid temporary KV layout")
    size = 2684354560 * (1 + int(extra))
    fs = os.statvfs(mount)
    if fs.f_bavail * fs.f_frsize < 2*size + (4 << 30):
        raise OSError("Insufficient free space for both temporary KV files")
    child = dict(source, KV_ENDPOINT="tmpfile")
    fds = []
    with ExitStack() as resources:
        for rank in (0, 1):
            fd = os.open(mount, os.O_TMPFILE | os.O_RDWR | os.O_DIRECT | os.O_CLOEXEC, 0o600)
            resources.callback(os.close, fd)
            # Keep prefix pages sparse. Writes are limited to cold offsets.
            os.ftruncate(fd, size)
            child["KV_CAP" + str(rank)] = str(fd)
            fds.append(fd)
        yield {"env": child, "pass_fds": tuple(fds)}
