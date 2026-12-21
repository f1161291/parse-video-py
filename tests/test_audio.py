"""音频提取功能测试：路径清洗、下载扩展名、/audio/extract 接口与 ffmpeg 调用。"""

import asyncio
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from parse_video_py import audio, web


@pytest.fixture()
def client():
    return TestClient(web.app)


@pytest.fixture()
def mock_download_client(monkeypatch):
    """拦截 /download 的上游流式请求，避免测试依赖外网。"""

    class FakeResponse:
        async def aiter_bytes(self):
            yield b"fake-media"

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        def stream(self, method, url, headers):
            return FakeResponse()

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

    monkeypatch.setattr(web.httpx, "AsyncClient", FakeClient)


class TestAudioHelpers:
    def test_safe_filename(self):
        assert audio.safe_filename('a/b\\c:d*e?f"g<h>i|j\r\n') == "abcdefghij"
        assert audio.safe_filename("   ..  ") == "audio"
        assert audio.safe_filename("", "video") == "video"
        assert audio.safe_filename("我的视频", "audio") == "我的视频"
        assert len(audio.safe_filename("长" * 200)) == 120

    def test_content_disposition(self):
        disp = audio.content_disposition("我的视频.mp3")
        assert "attachment;" in disp
        assert "filename*=UTF-8''" in disp
        assert "%E6%88%91" in disp
        ascii_part = disp.split("; filename*=UTF-8''")[0]
        assert ascii_part.startswith('attachment; filename="')
        assert ascii_part.endswith('.mp3"')

    def test_media_type_and_referer(self):
        assert audio.media_type_for(".mp3") == "audio/mpeg"
        assert audio.media_type_for("M4A") == "audio/mp4"
        assert audio.media_type_for("mp4") == "video/mp4"
        assert audio.media_type_for("unknown") == "application/octet-stream"
        assert audio.referer_for(None) == "https://www.douyin.com/"
        assert audio.referer_for("BiliBili") == "https://www.bilibili.com/"
        assert audio.referer_for("unknown") == "https://www.douyin.com/"

    @pytest.mark.parametrize(
        "url",
        [
            "",
            "ftp://example.com/a.mp4",
            "file:///etc/passwd",
            "https://user:pass@example.com/a.mp4",
            "http://example.com:8080/a.mp4",
        ],
    )
    def test_validate_media_url_rejects_unsafe(self, url):
        with pytest.raises(audio.AudioError):
            audio.validate_media_url(url)

    def test_validate_media_url_accepts_https(self):
        assert audio.validate_media_url("https://cdn.example.com/a.mp4") == (
            "https://cdn.example.com/a.mp4"
        )


class TestDownloadAudioExtension:
    def test_explicit_mp3_extension(self, client, monkeypatch, mock_download_client):
        monkeypatch.delenv("PARSE_VIDEO_DOWNLOAD_TOKEN", raising=False)
        resp = client.get(
            "/download",
            params={
                "u": "https://cdn.example.com/origin",
                "name": "标题",
                "ext": "mp3",
            },
        )
        assert resp.status_code == 200
        assert resp.content == b"fake-media"
        assert resp.headers["content-type"] == "audio/mpeg"
        assert "filename*=UTF-8''" in resp.headers["content-disposition"]
        assert ".mp3" in resp.headers["content-disposition"]

    def test_infer_audio_extension_from_url(
        self, client, monkeypatch, mock_download_client
    ):
        monkeypatch.delenv("PARSE_VIDEO_DOWNLOAD_TOKEN", raising=False)
        resp = client.get(
            "/download",
            params={"u": "https://cdn.example.com/music.m4a?token=1"},
        )
        assert resp.status_code == 200
        assert resp.headers["content-type"] == "audio/mp4"
        assert ".m4a" in resp.headers["content-disposition"]

    def test_default_video_extension(self, client, monkeypatch, mock_download_client):
        monkeypatch.delenv("PARSE_VIDEO_DOWNLOAD_TOKEN", raising=False)
        resp = client.get("/download", params={"u": "https://cdn.example.com/v"})
        assert resp.status_code == 200
        assert resp.headers["content-type"] == "video/mp4"

    def test_unsupported_extension(self, client, monkeypatch, mock_download_client):
        monkeypatch.delenv("PARSE_VIDEO_DOWNLOAD_TOKEN", raising=False)
        resp = client.get(
            "/download",
            params={"u": "https://cdn.example.com/v", "ext": "avi"},
        )
        assert resp.status_code == 400
        assert resp.json()["msg"] == "unsupported ext"

    def test_token_required(self, client, monkeypatch, mock_download_client):
        monkeypatch.setenv("PARSE_VIDEO_DOWNLOAD_TOKEN", "secret")
        resp = client.get("/download", params={"u": "https://cdn.example.com/v"})
        assert resp.status_code == 401
        assert (
            client.get(
                "/download",
                params={"u": "https://cdn.example.com/v", "token": "secret"},
            ).status_code
            == 200
        )


class TestExtractAudioEndpoint:
    def test_requires_token(self, client, monkeypatch):
        monkeypatch.setenv("PARSE_VIDEO_DOWNLOAD_TOKEN", "secret")
        resp = client.get("/audio/extract", params={"u": "https://cdn.example.com/v"})
        assert resp.status_code == 401
        assert resp.json()["msg"] == "unauthorized"

    @pytest.mark.parametrize(
        "params,msg",
        [
            ({}, "媒体直链不合法"),
            ({"u": "file:///etc/passwd"}, "媒体直链不合法"),
            (
                {"u": "https://cdn.example.com/v", "fmt": "wav"},
                "不支持的音频格式，可选 mp3 或 m4a",
            ),
        ],
    )
    def test_invalid_params(self, client, monkeypatch, params, msg):
        monkeypatch.delenv("PARSE_VIDEO_DOWNLOAD_TOKEN", raising=False)
        resp = client.get("/audio/extract", params=params)
        assert resp.status_code == 400
        assert resp.json()["msg"] == msg

    def test_success_streams_file_and_cleans_up(self, client, monkeypatch, tmp_path):
        monkeypatch.delenv("PARSE_VIDEO_DOWNLOAD_TOKEN", raising=False)
        tmpdir = tmp_path / "audio-out"
        tmpdir.mkdir()
        out_file = tmpdir / "audio.mp3"
        out_file.write_bytes(b"ID3-FAKE-AUDIO")

        captured = {}

        async def fake_prepare(u, name="", fmt="mp3", source=None):
            captured.update(u=u, name=name, fmt=fmt, source=source)
            return audio.PreparedAudio(
                path=out_file,
                display_name=audio.safe_filename(name, "audio") + "." + fmt,
                media_type=audio.AUDIO_FORMATS[fmt],
                _tmpdir=tmpdir,
            )

        monkeypatch.setattr(audio, "prepare_audio", fake_prepare)
        resp = client.get(
            "/audio/extract",
            params={
                "u": "https://cdn.example.com/v",
                "name": "测试视频",
                "fmt": "mp3",
                "source": "bilibili",
            },
        )
        assert resp.status_code == 200
        assert resp.content == b"ID3-FAKE-AUDIO"
        assert resp.headers["content-type"] == "audio/mpeg"
        assert ".mp3" in resp.headers["content-disposition"]
        assert captured == {
            "u": "https://cdn.example.com/v",
            "name": "测试视频",
            "fmt": "mp3",
            "source": "bilibili",
        }
        assert not tmpdir.exists()

    def test_audio_error_status_passthrough(self, client, monkeypatch):
        monkeypatch.delenv("PARSE_VIDEO_DOWNLOAD_TOKEN", raising=False)

        async def fake_prepare(**kwargs):
            raise audio.NoAudioTrackError()

        monkeypatch.setattr(audio, "prepare_audio", fake_prepare)
        resp = client.get("/audio/extract", params={"u": "https://cdn.example.com/v"})
        assert resp.status_code == 422
        assert resp.json()["msg"] == "视频中未检测到音轨"

    def test_unexpected_error_hides_details(self, client, monkeypatch):
        monkeypatch.delenv("PARSE_VIDEO_DOWNLOAD_TOKEN", raising=False)

        async def fake_prepare(**kwargs):
            raise RuntimeError("secret upstream https://internal.example/token")

        monkeypatch.setattr(audio, "prepare_audio", fake_prepare)
        resp = client.get("/audio/extract", params={"u": "https://cdn.example.com/v"})
        assert resp.status_code == 502
        assert resp.json()["msg"] == "音频提取失败"
        assert "internal.example" not in resp.text


class TestDownloadAndFFmpeg:
    def test_download_enforces_size_limit(self, monkeypatch, tmp_path):
        monkeypatch.setattr(audio, "MAX_SOURCE_BYTES", 64)

        class FakeResponse:
            def raise_for_status(self):
                pass

            async def aiter_bytes(self, chunk_size):
                yield b"x" * 32
                yield b"x" * 32
                yield b"x" * 32

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

        class FakeClient:
            def stream(self, method, url, headers):
                return FakeResponse()

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

        monkeypatch.setattr(audio, "create_async_client", lambda **kwargs: FakeClient())
        dest = tmp_path / "source"
        with pytest.raises(audio.AudioTooLargeError):
            asyncio.run(
                audio._download_source(
                    "https://cdn.example.com/v", dest, "https://www.douyin.com/"
                )
            )
        assert not dest.exists() or dest.stat().st_size <= 64

    def test_ffmpeg_command_and_no_audio_track(self, monkeypatch, tmp_path):
        captured = {}

        class FakeProc:
            returncode = 1

            async def communicate(self):
                return b"", b"Stream map '0:a:0' matches no streams."

        async def fake_exec(*cmd, **kwargs):
            captured["cmd"] = cmd
            return FakeProc()

        monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
        with pytest.raises(audio.NoAudioTrackError):
            asyncio.run(
                audio._run_ffmpeg(tmp_path / "src", tmp_path / "audio.mp3", "mp3")
            )
        assert captured["cmd"][0] == "ffmpeg"
        assert "-vn" in captured["cmd"]
        assert "-map" in captured["cmd"]
        assert "0:a:0" in captured["cmd"]
        assert "-c:a" in captured["cmd"]
        assert "libmp3lame" in captured["cmd"]

    def test_ffmpeg_missing_binary(self, monkeypatch, tmp_path):
        async def fake_exec(*cmd, **kwargs):
            raise FileNotFoundError("ffmpeg")

        monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
        with pytest.raises(audio.FFmpegUnavailableError):
            asyncio.run(
                audio._run_ffmpeg(tmp_path / "src", tmp_path / "audio.m4a", "m4a")
            )

    def test_prepare_audio_cleans_tempdir_on_failure(self, monkeypatch):
        created = []

        real_mkdtemp = audio.tempfile.mkdtemp

        def tracking_mkdtemp(*args, **kwargs):
            path = Path(real_mkdtemp(*args, **kwargs))
            created.append(path)
            return str(path)

        async def fail_download(*args, **kwargs):
            raise audio.AudioError("源视频下载失败", status_code=502)

        monkeypatch.setattr(audio.tempfile, "mkdtemp", tracking_mkdtemp)
        monkeypatch.setattr(audio, "_download_source", fail_download)
        with pytest.raises(audio.AudioError):
            asyncio.run(audio.prepare_audio("https://cdn.example.com/v"))
        assert created and not created[0].exists()
