"""連携処理は Blender を一時プロセスで実行し、実行結果を JSON で読み取ります。"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

from .io import encode, fresh, read


def blender_path(executable=None):
    requested = executable or os.environ.get("ASTRA_BLENDER")
    if requested:
        chosen=shutil.which(str(requested))
        if chosen and Path(chosen).is_file():
            return str(Path(chosen).absolute())
        raise ValueError("ツールは指定の Blender 実行ファイルを見つけられません。担当者はパスを確認してください。")
    exe=shutil.which("blender")
    if exe:
        return exe
    if sys.platform=="win32":
        folder=Path(os.environ.get("ProgramFiles",r"C:\Program Files"))/"Blender Foundation"
        found=sorted(folder.glob("Blender */blender.exe"),reverse=True)
        if found:
            return str(found[0])
    if sys.platform=="darwin":
        exe=Path("/Applications/Blender.app/Contents/MacOS/Blender")
        if exe.is_file():
            return str(exe)
    raise ValueError("ツールは Blender を検出できません。担当者は ASTRA_BLENDER に実行ファイルの絶対パスを指定してください。")


def _run(args, cwd, env, progress):
    with subprocess.Popen(args,cwd=cwd,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT) as proc:
        lines=[]
        try:
            for raw in proc.stdout:
                line=raw.decode("utf8",errors="replace")
                if line.startswith("ASTRA_PROGRESS "):
                    if progress is not None:
                        progress(json.loads(line[len("ASTRA_PROGRESS "):]))
                else:
                    lines.append(line)
            return proc.wait(),"".join(lines)
        except BaseException:
            if proc.poll() is None:
                proc.terminate()
            raise


@contextmanager
def _job_folder():
    folder = tempfile.TemporaryDirectory(prefix="astra-job-")
    try:
        yield folder.name
    finally:
        # Windows が Blender 終了後もしばらく作業場所を保持した場合だけ、同じ場所の後片付けを再試行します。
        for delay in (.05, .15, .35, .75, None):
            try:
                folder.cleanup()
                break
            except PermissionError as exc:
                if getattr(exc, "winerror", None) not in (5, 32) or delay is None:
                    raise
                time.sleep(delay)


def run_blender(mode,model,*,blender=None,log=None,progress=None,**options):
    src=Path(model).resolve(strict=True)
    if src.suffix.lower() not in (".glb",".gltf",".fbx",".vrm",".blend"):
        raise ValueError("ツールが読み込める入力は .blend、.glb、.gltf、.fbx、.vrm です。担当者は入力形式を確認してください。")
    with _job_folder() as temp:
        job=Path(temp)/"job.json"
        result=Path(temp)/"result.json"
        if progress is not None:
            if not callable(progress):
                raise ValueError("担当者は進捗を受け取る関数を progress に指定してください。")
            options["progress"]=True
        job.write_text(encode(dict(mode=mode,model=src,result=result,**options)),encoding='utf8')
        args=[blender_path(blender),"--background","--factory-startup","--disable-autoexec",
              "--python-exit-code","13","--python",str(Path(__file__).with_name("worker.py").resolve()),"--",str(job)]
        env=dict(os.environ,PYTHONUTF8="1",PYTHONNOUSERSITE="1")
        for k in ("PYTHONPATH","PYTHONHOME"):
            env.pop(k,None)
        returncode,msg=_run(args,temp,env,progress)
        if log is not None:
            with fresh(log) as f:
                f.write_text(msg,encoding='utf8')
        info=read(result) if result.exists() else {}
        if "error" in info:
            raise ValueError(info["error"])
        if returncode or not info:
            raise RuntimeError(f"Blender は処理を完了できませんでした。担当者はモデルと Blender の版を確認してください。終了値は {returncode} です。\n{msg[-1400:]}")
        return info
