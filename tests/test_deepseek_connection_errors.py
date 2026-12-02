from urllib.error import URLError
import ssl
import pytest
from autopilot.deepseek import DeepSeekModel,ModelTransportError


@pytest.mark.parametrize('reason,hint',[
    (ConnectionRefusedError(10061,'sensitive-proxy-url'),'连接被拒绝'),
    (PermissionError(10013,'secret-test-key'),'网络访问被拒绝'),
    (TimeoutError('secret-test-key'),'连接超时'),
    (ssl.SSLEOFError(8,'secret-test-key'),'握手连接被提前关闭'),
    ('secret-test-key','无法建立连接')])
def test_safe_connection_reason(monkeypatch,reason,hint):
    def fail(*args,**kwargs):raise URLError(reason)
    monkeypatch.setattr('autopilot.deepseek.urlopen',fail)
    with pytest.raises(ModelTransportError) as caught:
        DeepSeekModel('secret-test-key').complete([])
    assert hint in str(caught.value)
    assert 'secret-test-key' not in str(caught.value)
    assert 'sensitive-proxy-url' not in str(caught.value)
