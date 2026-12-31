"""配布処理は利用者が必要とするファイルを選び、本体とスキルを別々の ZIP に保存します。"""

import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import posixpath
import re
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src" / "astra_dance"
SKILL = "skills/astra-dance/"
REFERENCES = ("composition", "delivery", "design", "direction", "performance", "review", "rig")
GUIDES = ("composition", "install", "manual", "capabilities", "staging", "movement", "highlights", "elbow", "delivery", "beat-alignment",
          "channels", "protection", "diagram", "outline-materials")
BOUNDARY = b"<!-- end-user-guide -->"


def checked_wheel(wheel, version):
    name = f"astra_dance-{version}"
    if wheel.name != f"{name}-py3-none-any.whl":
        raise ValueError(f"配布担当者は本体の版に合わせて {name}-py3-none-any.whl を指定してください。")
    expected = {
        path.relative_to(SOURCE.parent).as_posix(): path
        for pattern in ("*.py", "schemas/*.py", "schemas/*.schema.json")
        for path in SOURCE.glob(pattern)
    }
    metadata = {f"{name}.dist-info/{entry}" for entry in
                ("METADATA", "WHEEL", "entry_points.txt", "top_level.txt", "RECORD")}
    data = wheel.read_bytes()
    with ZipFile(BytesIO(data)) as archive:
        names = archive.namelist()
        difference = set(names) ^ (set(expected) | metadata)
        if difference or len(names) != len(set(names)) or archive.testzip():
            raise ValueError(f"配布担当者はパッケージの収録範囲と破損を確認してください。差分は {sorted(difference)} です。")
        for key, source in expected.items():
            if archive.read(key).replace(b"\r\n", b"\n") != source.read_bytes().replace(b"\r\n", b"\n"):
                raise ValueError(f"配布担当者は {key} の変更後にパッケージを作成し直してください。")
        description = archive.read(f"{name}.dist-info/METADATA").replace(b"\r\n", b"\n")
        if description.partition(b"\n\n")[2].strip() != (ROOT / "docs/distribution.md").read_bytes().replace(b"\r\n", b"\n").strip():
            raise ValueError("配布担当者は導入案内の変更後にパッケージを作成し直してください。")
    return data


def package_bytes(folder, files):
    stream = BytesIO()
    with ZipFile(stream, "w") as archive:
        for path, data in sorted(files.items()):
            if path.endswith(".md"):
                for link in re.findall(r"\]\(([^)]+)\)", data.decode("utf8")):
                    if link.startswith(("https://", "http://", "#")):
                        continue
                    target = posixpath.normpath(posixpath.join(posixpath.dirname(path), link.split("#")[0]))
                    if target not in files:
                        raise ValueError(f"配布担当者は {path} 内のリンク先 {link} を確認してください。")
            item = ZipInfo(f"{folder}/{path}")
            item.create_system = 3
            item.external_attr = 0o100644 << 16
            archive.writestr(item, data, compress_type=ZIP_DEFLATED, compresslevel=9)
    with ZipFile(stream) as archive:
        if archive.testzip():
            raise ValueError("配布処理が ZIP の破損を検出しました。担当者はアーカイブを再作成してください。")
    return stream.getvalue()


def package(wheel, destination):
    version = re.search(r'^__version__ = "([0-9.]+)"', (SOURCE / "__init__.py").read_text("utf8"), re.M)[1]
    names = ["SKILL.md", "agents/openai.yaml", *(f"references/{ref}.md" for ref in REFERENCES)]
    skill = {path: (ROOT / SKILL / path).read_bytes() for path in names}
    names = ["install.ps1", "requirements/windows-py313.txt", "requirements/reference-py313.txt"]
    base = {path: (ROOT / path).read_bytes() for path in names}
    base.update({SKILL + path: data for path, data in skill.items()})
    for doc in GUIDES:
        path = f"docs/{doc}.md"
        base[path] = (ROOT / path).read_bytes().split(BOUNDARY)[0].rstrip() + b"\n"
    base["README.md"] = (ROOT / "docs/distribution.md").read_bytes()
    base[f"dist/{wheel.name}"] = checked_wheel(wheel, version)
    stem = f"Astra-Dance-{version}"
    archives = {
        f"{stem}.zip": package_bytes(stem, base),
        f"Astra-Dance-Skill-{version}.zip": package_bytes("astra-dance", skill),
    }
    # 処理は両方の ZIP を検査してから新しい保存先を作り、既存の配布物を維持します。
    destination.mkdir(parents=True, exist_ok=False)
    with (destination / "SHA256SUMS.txt").open("x", encoding="utf8", newline="\n") as sums:
        for filename, data in archives.items():
            (destination / filename).write_bytes(data)
            sums.write(f"{sha256(data).hexdigest()}  {filename}\n")
            print(f"{filename}  {len(data)} bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path, help="担当者は本体の .whl を指定します。")
    parser.add_argument("destination", type=Path, help="担当者は未使用の出力先を指定します。")
    args = parser.parse_args()
    try:
        package(args.wheel, args.destination)
    except (OSError, ValueError) as error:
        parser.error(str(error))
