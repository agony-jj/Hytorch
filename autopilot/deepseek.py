"""Minimal DeepSeek Chat Completions adapter using the standard library."""

from __future__ import annotations

import json
import ssl
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class ModelTransportError(Exception):
    """Network or provider failure, distinct from ambiguous user intent."""


def _connection_detail(exc):
    """Expose categories/codes without logging URLs, proxy credentials or keys."""
    reason = exc.reason if isinstance(exc, URLError) else exc
    code = getattr(reason, 'winerror', None) or getattr(reason, 'errno', None)
    if isinstance(reason, ssl.SSLEOFError):
        return 'TLS 握手连接被提前关闭；若使用代理，请尝试让 api.deepseek.com 绕过代理（NO_PROXY）'
    if isinstance(reason, ssl.SSLCertVerificationError):
        return 'TLS 证书校验失败，请检查系统时间及代理证书'
    if isinstance(reason, (TimeoutError,)):
        return '连接超时，请检查网络或代理'
    if code == 10013 or isinstance(reason, PermissionError):
        return '网络访问被拒绝，请检查防火墙、终端权限或运行环境限制'
    if code in (10061, 111) or isinstance(reason, ConnectionRefusedError):
        return '连接被拒绝，请检查代理是否启动及端口是否正确'
    if code in (11001, -2):
        return '域名解析失败，请检查 DNS 或代理'
    if isinstance(reason, ssl.SSLError):
        return 'TLS 连接失败，请检查代理与证书设置'
    return '无法建立连接，请检查当前终端的代理和网络设置'


class DeepSeekModel:
    URL = "https://api.deepseek.com/chat/completions"
    MODEL = "deepseek-flash"

    def __init__(self, api_key: str, timeout: float = 120.0):
        if not api_key or not api_key.strip():
            raise ValueError("运行时必须提供 API Key")
        self._api_key = api_key
        self.timeout = timeout

    def complete(self, messages: list[dict[str, str]]) -> str:
        payload = json.dumps({
            "model": self.MODEL,
            "messages": messages,
            "response_format": {"type": "json_object"},
            "stream": False,
            "thinking": {"type": "disabled"},
            "max_tokens": 8192,
        }, ensure_ascii=False).encode("utf-8")
        request = Request(
            self.URL,
            data=payload,
            headers={"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                body = json.load(response)
        except HTTPError as exc:
            detail = ""
            try:
                error_body = json.loads(exc.read(4096).decode("utf-8", errors="replace"))
                if isinstance(error_body, dict):
                    error = error_body.get("error", error_body)
                    if isinstance(error, dict):
                        detail = str(error.get("message", ""))
            except (OSError, ValueError, UnicodeError):
                pass
            detail = detail.replace(self._api_key, "[REDACTED]")[:240]
            suffix = f"：{detail}" if detail else ""
            raise ModelTransportError(f"DeepSeek 请求失败，HTTP {exc.code}{suffix}") from None
        except (URLError, TimeoutError, OSError) as exc:
            raise ModelTransportError(f"DeepSeek 连接失败：{type(exc).__name__}；{_connection_detail(exc)}") from None
        except (ValueError, UnicodeError):
            raise ModelTransportError("DeepSeek 返回了无法解析的响应") from None
        try:
            choice = body["choices"][0]
            if not isinstance(choice, dict):
                raise ValueError
            if choice.get("finish_reason") == "length":
                raise ModelTransportError("DeepSeek 输出达到 token 上限，JSON 可能被截断")
            content = choice["message"]["content"]
            if not isinstance(content, str) or not content.strip():
                raise ValueError
            return content
        except (KeyError, IndexError, TypeError, ValueError):
            raise ModelTransportError("DeepSeek 响应缺少有效文本内容") from None
