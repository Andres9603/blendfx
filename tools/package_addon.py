"""Empaqueta el puente compilado en una extensión Blender."""
import argparse
import platform
import struct
import tomllib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]


def binary_target(library):
    # Un DLL puede haberse compilado desde otro sistema. La máquina COFF
    # determina la plataforma que Blender permitirá instalar.
    if library.suffix.lower() in (".dll", ".pyd"):
        with library.open("rb") as f:
            header = f.read(64)
            if len(header) != 64 or header[:2] != b"MZ":
                raise ValueError("Se esperaba un DLL de Windows")
            f.seek(struct.unpack_from("<I", header, 60)[0])
            pe = f.read(26)
        if len(pe) != 26 or pe[:4] != b"PE\0\0" or pe[24:26] != b"\x0b\x02":
            raise ValueError("Se esperaba un módulo PE32+")
        machine = struct.unpack_from("<H", pe, 4)[0]
        flags = struct.unpack_from("<H", pe, 22)[0]
        arch = {0x8664: "x64", 0xAA64: "arm64"}.get(machine)
        if arch is None or not flags & 0x2000:
            raise ValueError("El archivo debe ser un DLL x64 o ARM64")
        return f"windows-{arch}", ".pyd"
    system = platform.system()
    os_name = {"Linux": "linux", "Darwin": "macos"}.get(system)
    arch = {"amd64": "x64", "x86_64": "x64", "aarch64": "arm64", "arm64": "arm64"}.get(platform.machine().lower())
    if not os_name or not arch or library.suffix != {"Linux": ".so", "Darwin": ".dylib"}[system]:
        raise ValueError("Formato incompatible con la plataforma anfitriona")
    return f"{os_name}-{arch}", ".so"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("library", type=Path)
    args = parser.parse_args()
    try:
        target, suffix = binary_target(args.library)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    addon = ROOT / "blender_addon" / "blendfx"
    manifest = (addon / "blender_manifest.toml").read_text()
    version = tomllib.loads(manifest)["version"]
    output = ROOT / "dist" / f"blendfx-{version}-{target}.zip"
    output.parent.mkdir(exist_ok=True)
    with ZipFile(output, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("blender_manifest.toml", manifest + f'\nplatforms = ["{target}"]\n')
        archive.write(addon / "__init__.py", "__init__.py")
        for example in ["onda_temporal.suax", "relieve.suax"]:
            archive.write(ROOT / "examples" / example, f"examples/{example}")
        archive.write(args.library, "blendfx_bridge" + suffix)
        for license in ["LICENSE-MIT", "LICENSE-APACHE"]:
            archive.write(ROOT / license, license)
    print(output)


if __name__ == "__main__":
    main()
