"""試写処理は連続画像または診断図を動画にし、指定があれば手元の音源と合わせます。"""

from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from PIL import Image, ImageDraw, ImageFont

from .io import fresh


def ffmpeg():
    name=os.environ.get("ASTRA_FFMPEG") or shutil.which("ffmpeg")
    if name:
        return str(name)
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError,RuntimeError) as exc:
        raise ValueError("動画の出力には FFmpeg が必要です。担当者は ASTRA_FFMPEG に実行ファイルのパスを設定してください。") from exc


def _error(log):
    log.seek(0)
    return log.read().decode('utf-8',errors='replace')[-900:]


@contextmanager
def _encoder(dest,size,rate,crf):
    w,h=size
    if w%2 or h%2 or not .1<=rate<=240 or not 0<=crf<=35:
        raise ValueError("担当者は動画の幅と高さに偶数を指定し、再生速度と画質の値を確認してください。")
    with tempfile.TemporaryFile() as log:
        args=[ffmpeg(),"-hide_banner","-v","error","-nostdin","-n","-f","rawvideo","-vcodec","rawvideo",
              "-s",f"{w}x{h}","-pix_fmt","rgb24","-r",f"{rate:.9f}","-i","pipe:0","-an",
              "-vf","scale=out_color_matrix=bt709:out_range=tv,format=yuv420p","-c:v","libx264",
              "-colorspace","bt709","-color_primaries","bt709","-color_trc","bt709",
              "-crf",str(crf),"-preset","fast","-movflags","+faststart",str(dest)]
        proc=subprocess.Popen(args,stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=log)
        try:
            yield proc.stdin
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("FFmpeg は動画を保存できませんでした。担当者は出力先と H.264 設定を確認してください。"+_error(log))
        except BaseException as exc:
            if proc.poll() is None:
                proc.terminate()
            proc.wait()
            if isinstance(exc,BrokenPipeError):
                raise RuntimeError("FFmpeg は画像の変換を中断しました。担当者はログを確認してください。"+_error(log)) from exc
            raise
        finally:
            if proc.stdin and not proc.stdin.closed:
                proc.stdin.close()


def encode_video(path,images,*,fps=30,crf=17):
    if Path(path).suffix.lower()!=".mp4":
        raise ValueError("担当者は動画の拡張子に .mp4 を指定してください。")
    it=iter(images)
    first=next(it,None)
    if first is None:
        raise ValueError("動画にする画像がありません。担当者はフレームの範囲を確認してください。")
    count=1
    with fresh(path) as dest:
        with _encoder(dest,first.size,fps,crf) as f:
            f.write(first.convert('RGB').tobytes())
            for frame in it:
                if frame.size!=first.size:
                    raise ValueError("画像の寸法が一致しません。担当者は同じ解像度の画像を指定してください。")
                f.write(frame.convert('RGB').tobytes())
                count+=1
    return dict(path=str(path),frames=count,width=first.width,height=first.height,fps=fps,duration=count/fps)


def _audio_filter(ranges, rate, speed):
    pace = speed
    filters = []
    while pace < .5:
        filters.append("atempo=0.5")
        pace *= 2.
    if pace != 1.:
        filters.append(f"atempo={pace:.10f}")
    # 処理は各カットを指定の長さにそろえ、速度を変えたときの末尾のずれを次のカットに持ち越しません。
    chains = []
    for i, (first, last) in enumerate(ranges):
        start = (first - 1) / rate
        end = last / rate
        length = (end - start) / speed
        chain = [f"[1:a:0]atrim=start={start:.10f}:end={end:.10f}", "asetpts=PTS-STARTPTS",
                 *filters, f"apad=whole_dur={length:.10f}", f"atrim=duration={length:.10f}[part{i}]"]
        chains.append(",".join(chain))
    chains.append("".join(f"[part{i}]" for i in range(len(ranges))) + f"concat=n={len(ranges)}:v=0:a=1[track]")
    return ";".join(chains)


def with_audio(path, images, audio, ranges, *, rate, step, speed, crf):
    """処理は元のフレーム番号から音の範囲を決め、短い試写をつないだときの時間差を抑えます。"""
    src = Path(audio)
    if str(src).startswith(("//", "\\\\")) or not src.is_file() or str(src.resolve()).startswith(("//", "\\\\")):
        raise ValueError("担当者は試写に使用できるローカル音源を --audio で指定してください。")
    if not .125 <= speed <= 2:
        raise ValueError("担当者は再生速度を 0.125 から 2 倍の範囲で指定してください。")
    with fresh(path) as dest:
        silent = dest.with_name("video-only.tmp.mp4" if dest.name != "video-only.tmp.mp4" else "frames.mp4")
        result = encode_video(silent, images, fps=rate*speed/step, crf=crf)
        if ranges is None:
            ranges = [[1, result["frames"] * step]]
        task = subprocess.run(
            [ffmpeg(), "-nostdin", "-v", "error", "-n", "-i", str(silent), "-protocol_whitelist", "file",
             "-i", str(src.resolve()), "-filter_complex", _audio_filter(ranges, rate, speed), "-map", "0:v:0", "-map", "[track]",
             "-map_metadata", "-1", "-map_chapters", "-1", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
             "-movflags", "+faststart", str(dest)], capture_output=True, check=False,
        )
        if task.returncode != 0:
            detail = task.stderr.decode("utf8", errors="replace")[-600:]
            raise ValueError("試写処理は音声を合わせられません。担当者は音源の形式と区間を確認してください。" + detail)
    return {**result, "path": str(path), "audio": True, "source_frames": ranges}


def open_frame(path):
    with Image.open(path) as im:
        return im.convert("RGB")


def _font(size):
    names=(r"C:\Windows\Fonts\YuGothB.ttc","/System/Library/Fonts/ヒラギノ角ゴシック W5.ttc",
           "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc","DejaVuSans.ttf","arial.ttf")
    for name in names:
        try:
            return ImageFont.truetype(name,size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def columns(images,labels=None):
    if len(images)==1 and not labels:
        return images[0]
    height=max(im.height for im in images)
    w=[round(im.width*height/im.height) for im in images]
    bar=(max(40,round(height*.084))+1)//2*2 if labels else 0
    total=sum(w)+4*(len(w)-1)
    out=Image.new('RGB',(total+total%2,height+bar),(13,25,39))
    draw=ImageDraw.Draw(out)
    x=0
    for i,(im,width) in enumerate(zip(images,w)):
        out.paste(im.resize((width,height),Image.Resampling.LANCZOS) if im.height!=height else im,(x,bar))
        if labels:
            color=["#7aded5","#ffae89","#a2c6ff","#f6d270"][i%4]
            draw.rectangle((x+14,bar*.31,x+18,bar*.71),color)
            text=labels[i]
            size=round(bar*.4)
            font=_font(size)
            while size>10 and draw.textlength(text,font=font)>width-42:
                size-=1
                font=_font(size)
            draw.text((x+30,bar*.48),text,font=font,anchor="lm",fill=(244,247,251))
        x+=width+4
    return out


def sheet(path,items,*,cols=4,thumb=320):
    if not items or not 1<=cols<=12 or not 96<=thumb<=2048:
        raise ValueError("担当者は画像を 1 枚以上、列数を 1 から 12、縮小幅を 96 から 2048 の範囲で指定してください。")
    cols=min(cols,len(items))
    h=round(thumb*items[0][1].height/items[0][1].width)
    rows=(len(items)+cols-1)//cols
    if cols*thumb*rows*(h+40)>120_000_000:
        raise ValueError("一覧画像の面積が大きすぎます。担当者は画像数か縮小幅を減らしてください。")
    img=Image.new('RGB',(cols*(thumb+5)+5,rows*(h+40)+6),(15,26,42))
    draw=ImageDraw.Draw(img)
    font=_font(16)
    for i,(caption,frame) in enumerate(items):
        x=(i%cols)*(thumb+5)+5
        y=(i//cols)*(h+40)+5
        draw.text((x+5,y+17),caption,fill=(214,228,248),font=font,anchor="lm")
        img.paste(frame.resize((thumb,h),Image.Resampling.LANCZOS),(x,y+34))
    with fresh(path) as temp:
        img.save(temp,format='PNG')
    return str(path)


def combine_videos(inputs,path,*,labels=None,speed=1.,crf=17,audio=None):
    if not 2<=len(inputs)<=4 or not .125<=speed<=2:
        raise ValueError("担当者は 2 から 4 本の比較動画と 0.125 から 2 倍の速度を指定してください。")
    if labels and len(labels)!=len(inputs):
        raise ValueError("担当者は各動画の説明を入力順に一つずつ指定してください。")
    try:
        import imageio_ffmpeg
    except ImportError as exc:
        raise ValueError("担当者は比較用の imageio-ffmpeg をインストールしてください。") from exc
    # 入力規則は同じ速度、同じ長さのローカルプレビューに限定します。
    readers=[imageio_ffmpeg.read_frames(str(Path(p).resolve(strict=True)),pix_fmt='rgb24') for p in inputs]
    try:
        meta=[next(r) for r in readers]
        rates=[m['fps'] for m in meta]
        if max(rates)-min(rates)>.001:
            raise ValueError("比較する動画のフレームレートが異なります。担当者は同じ条件で再出力してください。")
        def frames():
            try:
                for data in zip(*readers,strict=True):
                    images=[Image.frombytes('RGB',m["size"],chunk) for m,chunk in zip(meta,data)]
                    yield columns(images,labels)
            except ValueError as exc:
                raise ValueError("二つ以上の動画の長さが異なります。担当者は同じフレーム範囲で再出力してください。") from exc
        if audio is not None:
            return with_audio(path,frames(),audio,None,rate=rates[0],step=1,speed=speed,crf=crf)
        return encode_video(path,frames(),fps=rates[0]*speed,crf=crf)
    finally:
        for r in readers:
            r.close()
