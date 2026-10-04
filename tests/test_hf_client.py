"""The login wrapper must not print credentials or modify Git credential storage."""
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace


def load_client():
    path = Path(__file__).resolve().parents[1] / 'scripts/hf_client.py'
    spec = importlib.util.spec_from_file_location('hf_client_tested', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_login_disables_git_storage_and_never_prints_token(monkeypatch, capsys):
    client = load_client()
    token = 'hf_' + 'x' * 32
    seen = {}
    api = SimpleNamespace(whoami=lambda: {'name': 'owner', 'sensitive_unused': token})
    def login(**kwargs):
        seen.update(kwargs)
    monkeypatch.setitem(sys.modules, 'huggingface_hub', SimpleNamespace(
        HfApi=lambda: api, get_token=lambda: token, login=login))
    monkeypatch.setattr(client.getpass, 'getpass', lambda _: token)
    monkeypatch.setattr(sys, 'argv', ['hf_client.py', 'login'])
    assert client.main() == 0
    assert seen == {'token': token, 'add_to_git_credential': False}
    output = capsys.readouterr().out
    assert token not in output
    assert json.loads(output)['authenticated'] is True


def test_failed_login_does_not_dump_exception_containing_token(monkeypatch, capsys):
    client = load_client()
    token = 'hf_' + 'x' * 32
    def fail(**kwargs):
        raise RuntimeError('request failed with secret ' + token)
    monkeypatch.setitem(sys.modules, 'huggingface_hub', SimpleNamespace(
        HfApi=lambda: None, get_token=lambda: None, login=fail))
    monkeypatch.setattr(client.getpass, 'getpass', lambda _: token)
    monkeypatch.setattr(sys, 'argv', ['hf_client.py', 'login'])
    assert client.main() == 2
    assert token not in capsys.readouterr().out


def test_no_cached_token_does_not_call_network(monkeypatch, capsys):
    client = load_client()
    def unexpected():
        raise AssertionError('network must not be reached')
    monkeypatch.setitem(sys.modules, 'huggingface_hub', SimpleNamespace(
        HfApi=unexpected, get_token=lambda: None, login=unexpected))
    monkeypatch.setattr(sys, 'argv', ['hf_client.py', 'status'])
    assert client.main() == 2
    assert json.loads(capsys.readouterr().out)['reason'] == 'no_cached_token'


def test_missing_repository_is_not_created_or_reported_as_readable(monkeypatch, capsys):
    client = load_client()
    def missing(**kwargs):
        exc = RuntimeError('missing')
        exc.response = SimpleNamespace(status_code=404)
        raise exc
    api = SimpleNamespace(whoami=lambda: {'name': 'owner'}, repo_info=missing)
    monkeypatch.setitem(sys.modules, 'huggingface_hub', SimpleNamespace(
        HfApi=lambda: api, get_token=lambda: 'cached', login=lambda **kwargs: None))
    monkeypatch.setattr(sys, 'argv', ['hf_client.py', 'status', '--repo-id', 'owner/repo'])
    assert client.main() == 0
    result = json.loads(capsys.readouterr().out)
    assert result['repository']['readable'] is False
    assert result['repository_created'] is False
    assert result['write_upload_tested'] is False
