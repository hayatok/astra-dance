from pathlib import Path
from PIL import Image
import pytest
import imageio_ffmpeg

from astra_dance.production import render_preview,focus_frames
from astra_dance.video import encode_video,combine_videos
from astra_dance.motion import generate_motion
from astra_dance.plan import plan_choreography
from astra_dance.quality import evaluate


def test_preview_frames(tmp_path,rig,score):
    m=generate_motion(plan_choreography(score),rig)
    w=render_preview(m,tmp_path/"正面.png",width=480,height=600,frames=[8])
    assert Image.open(w['path']).size==(480,600)
    with pytest.raises(FileExistsError):
        render_preview(m,tmp_path/"正面.png",frames=[2])
    view=render_preview(m,tmp_path/"sheet.png",width=480,height=600,frames=[1,9,12,17],views="front,side")
    assert Path(view['path']).is_file()
    v=render_preview(m,tmp_path/"脈動.mp4",width=480,height=600,frames=range(1,33,2),speed=.5)
    assert v["frames"]==16 and v["fps"]==7.5
    frames=imageio_ffmpeg.read_frames(v["path"])
    metadata=next(frames)
    assert metadata["fps"]==pytest.approx(7.5)
    assert len(list(frames))==16
    assert focus_frames(m,evaluate(m))
    with pytest.raises(ValueError):
        render_preview(m,tmp_path/"irregular.mp4",width=480,height=600,frames=[1,8,11])
    with pytest.raises(ValueError):
        render_preview(m,tmp_path/"empty.png",frames=[])


def test_video_pairs(tmp_path):
    files=[]
    for i,count in enumerate([12,12,8]):
        name=tmp_path/f"part{i}.mp4"
        files.append(name)
        encode_video(name,(Image.new("RGB",(134,210),(240,5*i,16*j)) for j in range(count)),fps=24)
    out=combine_videos(files[:2],tmp_path/"compare.mp4",labels=["A","B"])
    assert out['frames']==12 and out["width"]==272
    import wave
    track=tmp_path/"track.wav"
    with wave.open(str(track),"wb") as writer:
        writer.setparams((1,2,16000,0,"NONE",""))
        writer.writeframes(bytes(16000))
    cut=combine_videos(files[:2],tmp_path/"song.mp4",audio=track,speed=.5)
    assert cut["audio"] and cut["duration"]==1 and cut["source_frames"]==[[1,12]]
    reader=imageio_ffmpeg.read_frames(cut["path"])
    assert next(reader)["audio_codec"]=="aac"
    reader.close()
    with pytest.raises(ValueError):
        combine_videos(files[1:],tmp_path/"fail.mp4")
    assert not (tmp_path/"fail.mp4").exists()
