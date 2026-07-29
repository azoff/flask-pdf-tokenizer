"""Tests for inline_images (clean_html's <img> handling).

Every <img> must leave clean_html as either a data: URI or nothing at all:
wkhtmltopdf hangs on unreachable remote images (wkhtmltopdf#4408), so no
remote URL may survive into its input. Failures strip the tag with a
logging.warning and never raise.
"""
import base64
import logging

import pytest
import requests

import main

PNG_BYTES = b"\x89PNG fake image bytes"
PNG_DATA_URI = f"data:image/png;base64,{base64.b64encode(PNG_BYTES).decode()}"


class FakeResponse:
    def __init__(self, content=PNG_BYTES, content_type="image/png", status=200):
        self.content = content
        self.headers = {"content-type": content_type}
        self.status_code = status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code}")


def fake_get(response=None, error=None):
    def _get(url, timeout):
        if error:
            raise error
        return response

    return _get


def test_data_uri_passes_through_untouched(monkeypatch):
    def explode(url, timeout):  # a data: URI must not trigger a fetch
        raise AssertionError("fetch attempted for a data: URI")

    monkeypatch.setattr(main.requests, "get", explode)
    html = f'<p>hi</p><img src="{PNG_DATA_URI}" alt="logo">'
    assert main.inline_images(html) == html


def test_remote_image_inlined_as_data_uri(monkeypatch):
    monkeypatch.setattr(main.requests, "get", fake_get(FakeResponse()))
    out = main.inline_images('<img src="https://example.com/a.png" alt="a">')
    assert PNG_DATA_URI in out
    assert "example.com" not in out
    assert 'alt="a"' in out


def test_content_type_parameters_are_dropped(monkeypatch):
    monkeypatch.setattr(main.requests, "get", fake_get(
        FakeResponse(content_type="image/png; charset=binary")))
    out = main.inline_images('<img src="https://example.com/a.png">')
    assert PNG_DATA_URI in out


def test_failed_fetch_strips_tag_and_warns(monkeypatch, caplog):
    monkeypatch.setattr(main.requests, "get", fake_get(
        error=requests.ConnectionError("boom")))
    with caplog.at_level(logging.WARNING):
        out = main.inline_images('<p>x</p><img src="https://dead.example/a.png"><p>y</p>')
    assert out == "<p>x</p><p>y</p>"
    assert "dead.example" in caplog.text


def test_http_error_strips_tag_and_warns(monkeypatch, caplog):
    monkeypatch.setattr(main.requests, "get", fake_get(FakeResponse(status=403)))
    with caplog.at_level(logging.WARNING):
        out = main.inline_images('<img src="https://gated.example/a.png">')
    assert "<img" not in out
    assert "gated.example" in caplog.text


def test_non_image_content_type_strips_tag(monkeypatch, caplog):
    monkeypatch.setattr(main.requests, "get", fake_get(
        FakeResponse(content=b"<html>login</html>", content_type="text/html")))
    with caplog.at_level(logging.WARNING):
        out = main.inline_images('<img src="https://example.com/expired-signed-url">')
    assert "<img" not in out
    assert "text/html" in caplog.text


def test_per_image_cap_strips_tag(monkeypatch, caplog):
    big = b"x" * (main.INLINE_IMAGE_MAX_BYTES + 1)
    monkeypatch.setattr(main.requests, "get", fake_get(FakeResponse(content=big)))
    with caplog.at_level(logging.WARNING):
        out = main.inline_images('<img src="https://example.com/huge.png">')
    assert "<img" not in out
    assert "per-image cap" in caplog.text


def test_total_cap_strips_overflow_but_keeps_earlier_images(monkeypatch, caplog):
    chunk = b"x" * (main.INLINE_IMAGE_TOTAL_MAX_BYTES - 1)
    monkeypatch.setattr(main, "INLINE_IMAGE_MAX_BYTES", len(chunk) + 10)
    monkeypatch.setattr(main.requests, "get", fake_get(FakeResponse(content=chunk)))
    with caplog.at_level(logging.WARNING):
        out = main.inline_images(
            '<img src="https://example.com/1.png"><img src="https://example.com/2.png">')
    assert out.count("data:image/png;base64,") == 1
    assert "total inlining cap" in caplog.text


def test_non_fetchable_src_strips_tag(monkeypatch, caplog):
    monkeypatch.setattr(main.requests, "get", fake_get(FakeResponse()))
    with caplog.at_level(logging.WARNING):
        out = main.inline_images('<img src="/relative/logo.png"><img>')
    assert "<img" not in out


def test_srcset_is_dropped_from_inlined_tag(monkeypatch):
    monkeypatch.setattr(main.requests, "get", fake_get(FakeResponse()))
    out = main.inline_images(
        '<img src="https://example.com/a.png" srcset="https://example.com/a2x.png 2x">')
    assert "srcset" not in out
    assert "example.com" not in out
    assert PNG_DATA_URI in out


def test_clean_html_keeps_data_uri_images(monkeypatch):
    # The old blanket strip removed even pre-inlined images; clean_html must
    # now let them through to wkhtmltopdf.
    def explode(url, timeout):
        raise AssertionError("fetch attempted for a data: URI")

    monkeypatch.setattr(main.requests, "get", explode)
    out = main.clean_html(f'<img src="{PNG_DATA_URI}">')
    assert PNG_DATA_URI in out
    assert "charset" in out  # the header injection still happens
