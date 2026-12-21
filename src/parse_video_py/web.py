import base64
import dataclasses
import os
import secrets
from pathlib import Path

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from fastapi_mcp import FastApiMCP
from starlette.background import BackgroundTask

from parse_video_py import VideoSource, audio, parse_video_id, parse_video_share_url
from parse_video_py.outbound import ResponseTooLargeError
from parse_video_py.parser import UnsupportedShareUrlError
from parse_video_py.utils import extract_url


def _get_templates_dir() -> str:
    # 模板已移入 src/parse_video_py/templates/，与 web.py 同级
    templates_dir = Path(__file__).parent / "templates"
    if templates_dir.is_dir():
        return str(templates_dir)
    raise FileNotFoundError("templates 目录未找到")


class BasicAuthMiddleware:
    """全局 Basic Auth 中间件，覆盖全部路由与 MCP 挂载点。

    - 用户名/密码均已配置：所有请求要求 Basic Auth
    - 只配置其一：视为配置错误，一律 401（fail closed），不再静默开放
    - 均未配置：公开访问
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        username = os.getenv("PARSE_VIDEO_USERNAME")
        password = os.getenv("PARSE_VIDEO_PASSWORD")
        if username and password:
            authorized = await self._check_credentials(scope)
            if not authorized:
                response = JSONResponse(
                    {"code": 401, "msg": "未授权访问"},
                    status_code=401,
                    headers={"WWW-Authenticate": 'Basic realm="parse-video-py"'},
                )
                await response(scope, receive, send)
                return
        elif username or password:
            # 只配置了用户名或密码其一：拒绝所有请求，避免静默开放
            response = JSONResponse(
                {"code": 401, "msg": "服务鉴权配置不完整"},
                status_code=401,
                headers={"WWW-Authenticate": 'Basic realm="parse-video-py"'},
            )
            await response(scope, receive, send)
            return

        await self.app(scope, receive, send)

    @staticmethod
    async def _check_credentials(scope) -> bool:
        auth_header = None
        for name, value in scope.get("headers", []):
            if name == b"authorization":
                auth_header = value
                break
        if not auth_header or not auth_header.startswith(b"Basic "):
            return False
        try:
            decoded = base64.b64decode(auth_header[6:], validate=True)
        except ValueError:  # binascii.Error 是其子类
            return False
        # 全程按 bytes 比较：compare_digest 的 str 重载不接受非 ASCII，
        # 攻击者提交任意字节凭据时必须走受控 401 而不是 TypeError → 500
        credentials, _, user_password = decoded.partition(b":")
        username = os.getenv("PARSE_VIDEO_USERNAME", "").encode("utf-8")
        password = os.getenv("PARSE_VIDEO_PASSWORD", "").encode("utf-8")
        return secrets.compare_digest(credentials, username) and secrets.compare_digest(
            user_password, password
        )


def parse_error_message(err: Exception) -> str:
    """对外错误文案：不回显上游 URL、内部异常细节。"""
    if isinstance(err, UnsupportedShareUrlError):
        return str(err)
    if isinstance(err, httpx.TimeoutException):
        return "解析超时"
    if isinstance(err, ResponseTooLargeError):
        return "上游响应超出大小限制"
    return "解析失败，请确认链接或视频 ID 后重试"


def _download_token_ok(token: str) -> bool:
    """下载/音频导出的可选共享 token 校验，未配置时开放。"""
    expected = os.getenv("PARSE_VIDEO_DOWNLOAD_TOKEN", "")
    if not expected:
        return True
    return secrets.compare_digest(token, expected)


app = FastAPI()

# 全局 Basic Auth：覆盖业务路由与 MCP 挂载点
app.add_middleware(BasicAuthMiddleware)

mcp = FastApiMCP(app)
mcp.mount_http()

templates = Jinja2Templates(directory=_get_templates_dir())


@app.get("/", response_class=HTMLResponse)
async def read_item(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "title": "视频解析",
        },
    )


@app.get("/video/share/url/parse")
async def share_url_parse(url: str):
    video_share_url = extract_url(url)
    if video_share_url is None:
        return {
            "code": 400,
            "msg": "未检测到有效的分享链接",
        }

    try:
        video_info = await parse_video_share_url(video_share_url)
        return {
            "code": 200,
            "msg": "解析成功",
            "data": dataclasses.asdict(video_info),
        }
    except Exception as err:
        return {
            "code": 500,
            "msg": parse_error_message(err),
        }


@app.get("/video/id/parse")
async def video_id_parse(source: VideoSource, video_id: str):
    try:
        video_info = await parse_video_id(source, video_id)
        return {
            "code": 200,
            "msg": "解析成功",
            "data": dataclasses.asdict(video_info),
        }
    except Exception as err:
        return {
            "code": 500,
            "msg": parse_error_message(err),
        }


# ---------------------------------------------------------------------------
# 同源视频下载代理
# 解析出的视频直链位于 *.365yg.com 等动态 CDN 域名，跨站下载时浏览器会忽略
# <a download> 的文件名，且小程序真机 downloadFile 受合法域名限制。此路由让
# 浏览器/小程序从本站域名下载视频流，并通过 Content-Disposition 用标题命名。
# ---------------------------------------------------------------------------
@app.get("/download")
async def download_with_title(
    u: str = "",
    name: str = "",
    token: str = "",
    ext: str = "",
    source: str = "",
):
    import urllib.parse

    from fastapi.responses import StreamingResponse

    # 可选鉴权：配置 PARSE_VIDEO_DOWNLOAD_TOKEN 后必须带匹配的 token，
    # 防止本接口被当作公开的中转代理滥用。未配置时保持开放（个人使用）。
    if not _download_token_ok(token):
        return JSONResponse({"code": 401, "msg": "unauthorized"}, status_code=401)

    if not u:
        return JSONResponse({"code": 400, "msg": "missing url"}, status_code=400)
    try:
        parsed = urllib.parse.urlsplit(u)
    except ValueError:
        return JSONResponse({"code": 400, "msg": "invalid url"}, status_code=400)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return JSONResponse({"code": 400, "msg": "invalid url"}, status_code=400)

    # 显式 ext 优先；否则按直链后缀推断，原生音频直链自动输出音频类型
    ext = ext.lower().lstrip(".")
    if not ext:
        suffix = Path(urllib.parse.urlsplit(u).path).suffix.lower().lstrip(".")
        ext = suffix if suffix in audio.MEDIA_TYPES else "mp4"
    if ext not in audio.MEDIA_TYPES:
        return JSONResponse({"code": 400, "msg": "unsupported ext"}, status_code=400)

    # 清洗标题作为文件名，去掉路径分隔符等非法字符
    safe = audio.safe_filename(name, "video")
    disp = audio.content_disposition(safe + "." + ext)

    async def stream():
        async with httpx.AsyncClient(follow_redirects=True, timeout=180) as client:
            async with client.stream(
                "GET",
                u,
                headers={
                    "User-Agent": "Mozilla/5.0",
                    "Referer": audio.referer_for(source or None),
                },
            ) as resp:
                async for chunk in resp.aiter_bytes():
                    yield chunk

    return StreamingResponse(
        stream(),
        media_type=audio.media_type_for(ext),
        headers={"Content-Disposition": disp},
    )


# ---------------------------------------------------------------------------
# 通用音频提取：解析出的视频直链 -> 下载 -> ffmpeg 抽取独立音轨 -> mp3/m4a
# 与 /download 共用可选 PARSE_VIDEO_DOWNLOAD_TOKEN，避免被当作公开转码代理
# ---------------------------------------------------------------------------
@app.get("/audio/extract")
async def extract_audio(
    u: str = "",
    name: str = "",
    fmt: str = "mp3",
    token: str = "",
    source: str = "",
):
    if not _download_token_ok(token):
        return JSONResponse({"code": 401, "msg": "unauthorized"}, status_code=401)

    try:
        prepared = await audio.prepare_audio(
            u=u,
            name=name,
            fmt=fmt,
            source=source or None,
        )
    except audio.AudioError as err:
        return JSONResponse(
            {"code": err.status_code, "msg": err.message},
            status_code=err.status_code,
        )
    except Exception:
        return JSONResponse(
            {"code": 502, "msg": "音频提取失败"},
            status_code=502,
        )

    return FileResponse(
        prepared.path,
        media_type=prepared.media_type,
        headers={
            "Content-Disposition": prepared.content_disposition(),
            "Cache-Control": "no-store",
        },
        background=BackgroundTask(prepared.cleanup),
    )


# ---------------------------------------------------------------------------
# 同源视频预览代理
# 供网页 <video> 播放器使用：转发视频流并设置抖音 Referer 规避 403，
# 同时透传 Range / Content-Range 让浏览器能拖动进度条。
# ---------------------------------------------------------------------------
@app.get("/preview")
async def preview_video(request: Request, u: str = "", token: str = ""):
    import urllib.parse

    from fastapi.responses import StreamingResponse

    # 与 /download 共用同一可选鉴权
    expected = os.getenv("PARSE_VIDEO_DOWNLOAD_TOKEN", "")
    if expected and not secrets.compare_digest(token, expected):
        return JSONResponse({"code": 401, "msg": "unauthorized"}, status_code=401)

    if not u:
        return JSONResponse({"code": 400, "msg": "missing url"}, status_code=400)
    try:
        parsed = urllib.parse.urlsplit(u)
    except ValueError:
        return JSONResponse({"code": 400, "msg": "invalid url"}, status_code=400)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return JSONResponse({"code": 400, "msg": "invalid url"}, status_code=400)

    upstream_headers = {
        "User-Agent": "Mozilla/5.0",
        "Referer": "https://www.douyin.com/",
    }
    # 转发浏览器的 Range 请求头，支持拖动播放进度
    range_header = request.headers.get("range")
    if range_header:
        upstream_headers["Range"] = range_header

    client = httpx.AsyncClient(follow_redirects=True, timeout=180)
    try:
        upstream = await client.send(
            client.build_request("GET", u, headers=upstream_headers), stream=True
        )
    except Exception:
        await client.aclose()
        return JSONResponse({"code": 502, "msg": "upstream error"}, status_code=502)

    # 回传分段相关响应头，浏览器才能正确计算时长与拖动
    resp_headers = {"Cache-Control": "no-store"}
    for key in ("content-range", "accept-ranges", "content-length"):
        val = upstream.headers.get(key)
        if val:
            resp_headers[key] = val

    async def stream_body():
        try:
            async for chunk in upstream.aiter_bytes():
                yield chunk
        finally:
            await upstream.aclose()
            await client.aclose()

    return StreamingResponse(
        stream_body(),
        status_code=upstream.status_code,  # 200 或 206
        media_type=upstream.headers.get("content-type", "video/mp4"),
        headers=resp_headers,
    )


mcp.setup_server()
