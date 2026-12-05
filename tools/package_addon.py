"""Empaqueta el puente compilado para la plataforma actual en una extensión Blender."""
import argparse
import platform
import tomllib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("library", type=Path)
    args = parser.parse_args()
    system = platform.system()
    arch = {"AMD64": "x64", "x86_64": "x64", "aarch64": "arm64", "arm64": "arm64"}[platform.machine()]
    os_name = {"Linux": "linux", "Windows": "windows", "Darwin": "macos"}[system]
    target = f"{os_name}-{arch}"
    addon = ROOT / "blender_addon" / "blendfx"
    manifest = (addon / "blender_manifest.toml").read_text()
    version = tomllib.loads(manifest)["version"]
    output = ROOT / "dist" / f"blendfx-{version}-{target}.zip"
    output.parent.mkdir(exist_ok=True)
    with ZipFile(output, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("blender_manifest.toml", manifest + f'\nplatforms = ["{target}"]\n')
        archive.write(addon / "__init__.py", "__init__.py")
        suffix = ".pyd" if system == "Windows" else ".so"
        archive.write(args.library, "blendfx_bridge" + suffix)
        for license in ["LICENSE-MIT", "LICENSE-APACHE"]:
            archive.write(ROOT / license, license)
    print(output)


if __name__ == "__main__":
    main()
