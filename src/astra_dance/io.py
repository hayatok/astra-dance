"""各処理は既存の入力を保護し、最後に完成したファイルを公開します。"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np


def read(path):
    try:
        with Path(path).open(encoding="utf-8-sig") as f:
            return json.load(f, parse_constant=_invalid)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"ツールは {path} を JSON として読めません。担当者はパスと文字コード、構文を確認してください。詳細は {exc} です。") from exc


def _invalid(value):
    raise ValueError(f"入力に有限数でない値 {value} があります。担当者は数値を修正してください。")


def _convert(x):
    if isinstance(x,np.ndarray):
        return x.tolist()
    if isinstance(x,np.generic):
        return x.item()
    if isinstance(x,Path):
        return str(x)
    raise TypeError(f"ツールは {type(x).__name__} を JSON に変換できません。")


def encode(data,pretty=False):
    return json.dumps(data,ensure_ascii=False,allow_nan=False,default=_convert,
                      indent=2 if pretty else None,separators=None if pretty else (",",":"))


def fingerprint(data):
    return hashlib.sha256(json.dumps(data,sort_keys=True,ensure_ascii=False,allow_nan=False,default=_convert).encode()).hexdigest()


def available(path):
    p=Path(path).absolute()
    if p.exists() or p.is_symlink():
        raise FileExistsError(f"出力先 {p} は既に存在します。担当者は別の出力名を指定してください。")
    p.parent.mkdir(exist_ok=True,parents=True)
    return p


@contextlib.contextmanager
def fresh(path):
    dest=available(path)
    with tempfile.TemporaryDirectory(prefix=".astra-",dir=dest.parent) as temp:
        p=Path(temp)/dest.name
        yield p
        if not p.is_file() or p.stat().st_size==0:
            raise RuntimeError(f"ツールは {dest} を保存できませんでした。担当者は実行ログを確認してください。")
        if os.name=="nt":
            p.rename(dest)
        else:
            os.link(p,dest)


def write(path,data,pretty=True):
    with fresh(path) as p:
        p.write_text(encode(data,pretty)+"\n",encoding="utf-8")
    return Path(path)
