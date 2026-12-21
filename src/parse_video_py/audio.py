"""音频提取：下载解析出的媒体直链，用 ffmpeg 抽取独立音轨。

设计边界：
- 解析层仍只返回直链，不下载媒体；音频提取按需触发
- 媒体流下载复用 utils.create_async_client()（继承 PARSE_VIDEO_PROXY 与
  trust_env=False），但不挂 CheckedAsyncTransport，因为该 transport 的
  16 MiB 响应上限用于解析 API 响应，无法承载完整视频流
- 独立设置源视频体积上限、ffmpeg 超时与并发上限，防止资源耗尽
- 临时文件始终清理，错误信息不回显上游 URL 或 ffmpeg 原始 stderr
"""

import asyncio
import dataclasses
import shutil
import tempfile
import urllib.parse
from pathlib import Path

import httpx

from .outbound import http_hostname
from .utils import create_async_client

# 支持的输出格式：格式 -> MIME 类型
AUDIO_FORMATS: dict[str, str] = {
    "mp3": "audio/mpeg",
    "m4a": "audio/mp4",
}

# /download 可能输出的媒体类型
MEDIA_TYPES: dict[str, str] = {
    **AUDIO_FORMATS,
    "mp4": "video/mp4",
}

# 源视频下载上限（100 MiB）与 ffmpeg 转码超时（秒）
MAX_SOURCE_BYTES = 100 * 1024 * 1024
FFMPEG_TIMEOUT = 180
MAX_CONCURRENT_EXTRACTIONS = 2

_extraction_sem = asyncio.Semaphore(MAX_CONCURRENT_EXTRACTIONS)

# 常见平台 Referer，用于绕过 CDN 的防盗链；默认与既有 /download、/preview 一致
_SOURCE_REFERERS: dict[str, str] = {
    "douyin": "https://www.douyin.com/",
    "kuaishou": "https://www.kuaishou.com/",
    "bilibili": "https://www.bilibili.com/",
    "redbook": "https://www.xiaohongshu.com/",
    "weibo": "https://weibo.com/",
    "weishi": "https://weishi.qq.com/",
    "xigua": "https://www.ixigua.com/",
    "qqvideo": "https://v.qq.com/",
    "sohu": "https://www.sohu.com/",
    "cctv": "https://www.cctv.com/",
    "twitter": "https://x.com/",
    "acfun": "https://www.acfun.cn/",
    "haokan": "https://haokan.baidu.com/",
    "huya": "https://www.huya.com/",
    "meipai": "https://www.meipai.com/",
    "xinpianchang": "https://www.xinpianchang.com/",
    "pipixia": "https://www.pipixia.com/",
    "zuiyou": "https://www.xiaozhiyou.com/",
    "quanmin": "https://quanmin.hao222.com/",
    "lishipin": "https://www.lishipin.com/",
    "doupai": "https://www.doupai.com/",
    "pipigaoxiao": "https://www.pipigaoxiao.com/",
    "quanminkge": "https://kg.qq.com/",
    "sixroom": "https://www.6.cn/",
    "lvzhou": "https://www.lvzhou.com/",
}


class AudioError(Exception):
    """音频提取过程中的受控错误，message 可直接对外展示。"""

    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.message = message
        self.status_code = status_code


class AudioTooLargeError(AudioError):
    def __init__(self):
        super().__init__("源视频体积超过限制", status_code=413)


class NoAudioTrackError(AudioError):
    def __init__(self):
        super().__init__("视频中未检测到音轨", status_code=422)


class FFmpegUnavailableError(AudioError):
    def __init__(self):
        super().__init__("服务未安装音频处理组件", status_code=503)


@dataclasses.dataclass
class PreparedAudio:
    """已生成的音频文件及响应元信息。"""

    path: Path
    display_name: str
    media_type: str
    _tmpdir: Path

    def content_disposition(self) -> str:
        return content_disposition(self.display_name)

    def cleanup(self) -> None:
        shutil.rmtree(self._tmpdir, ignore_errors=True)


def safe_filename(name: str, default: str = "audio") -> str:
    """清洗标题作为下载文件名，拒绝路径分隔符、控制字符与路径穿越。"""
    cleaned = "".join(c for c in (name or "") if c not in '\\/:*?"<>|\r\n\x00')
    cleaned = cleaned.strip().strip(".").strip()
    if not cleaned or cleaned in (".", ".."):
        return default
    return cleaned[:120]


def content_disposition(filename: str) -> str:
    """生成带 ASCII 回退与 UTF-8 扩展名的 Content-Disposition。"""
    ascii_name = "".join(c if 32 <= ord(c) < 127 else "_" for c in filename)
    ascii_name = ascii_name.replace('"', "_").strip() or "audio"
    return (
        f"attachment; filename=\"{ascii_name}\"; filename*=UTF-8''"
        + urllib.parse.quote(filename)
    )


def media_type_for(ext: str) -> str:
    """根据扩展名返回媒体类型，未知扩展名按二进制流处理。"""
    return MEDIA_TYPES.get(ext.lower().lstrip("."), "application/octet-stream")


def referer_for(source: str | None = None) -> str:
    """按平台标识返回对应 Referer，未知平台回退到默认 Referer。"""
    if not source:
        return _SOURCE_REFERERS["douyin"]
    return _SOURCE_REFERERS.get(source.lower(), _SOURCE_REFERERS["douyin"])


def validate_media_url(u: str) -> str:
    """校验待下载的媒体直链：仅允许 http(s)、无 userinfo、默认端口。"""
    if http_hostname(u) is None:
        raise AudioError("媒体直链不合法")
    return u


async def _download_source(url: str, dest: Path, referer: str) -> None:
    """流式下载源媒体到临时文件，累计字节数超限时立即中止。"""
    headers = {
        "User-Agent": "Mozilla/5.0",
        "Referer": referer,
    }
    timeout = httpx.Timeout(60.0, connect=10.0, read=60.0)
    async with create_async_client(follow_redirects=True, timeout=timeout) as client:
        try:
            async with client.stream("GET", url, headers=headers) as resp:
                resp.raise_for_status()
                total = 0
                with dest.open("wb") as f:
                    async for chunk in resp.aiter_bytes(64 * 1024):
                        total += len(chunk)
                        if total > MAX_SOURCE_BYTES:
                            raise AudioTooLargeError()
                        f.write(chunk)
                if total == 0:
                    raise AudioError("源视频内容为空", status_code=502)
        except httpx.HTTPError as err:
            raise AudioError("源视频下载失败", status_code=502) from err


async def _run_ffmpeg(src: Path, dst: Path, fmt: str) -> None:
    """调用 ffmpeg 抽取首条音轨，全程使用参数数组，不经过 shell。"""
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(src),
        "-vn",
        "-map",
        "0:a:0",
        "-b:a",
        "192k",
    ]
    if fmt == "mp3":
        cmd += ["-c:a", "libmp3lame", "-f", "mp3", str(dst)]
    else:
        cmd += ["-c:a", "aac", "-f", "ipod", str(dst)]

    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
        )
    except FileNotFoundError as err:
        raise FFmpegUnavailableError() from err

    try:
        _, stderr = await asyncio.wait_for(proc.communicate(), FFMPEG_TIMEOUT)
    except asyncio.TimeoutError as err:
        proc.kill()
        await proc.wait()
        raise AudioError("音频提取超时", status_code=504) from err

    if proc.returncode != 0:
        detail = stderr.decode("utf-8", "replace") if stderr else ""
        if "matches no streams" in detail or "does not contain any stream" in detail:
            raise NoAudioTrackError()
        raise AudioError("音频提取失败", status_code=502)


async def prepare_audio(
    u: str,
    name: str = "",
    fmt: str = "mp3",
    source: str | None = None,
) -> PreparedAudio:
    """下载媒体并抽取独立音轨，返回待发送的音频文件。

    调用方负责在响应结束后调用 PreparedAudio.cleanup() 清理临时文件。
    """
    fmt = fmt.lower()
    if fmt not in AUDIO_FORMATS:
        raise AudioError("不支持的音频格式，可选 mp3 或 m4a")
    validate_media_url(u)

    tmpdir = Path(tempfile.mkdtemp(prefix="parse-video-audio-"))
    src = tmpdir / "source"
    dst = tmpdir / f"audio.{fmt}"
    try:
        async with _extraction_sem:
            await _download_source(u, src, referer_for(source))
            await _run_ffmpeg(src, dst, fmt)
        if not dst.is_file() or dst.stat().st_size == 0:
            raise AudioError("音频提取结果为空", status_code=502)
        return PreparedAudio(
            path=dst,
            display_name=safe_filename(name, "audio") + "." + fmt,
            media_type=AUDIO_FORMATS[fmt],
            _tmpdir=tmpdir,
        )
    except BaseException:
        shutil.rmtree(tmpdir, ignore_errors=True)
        raise
