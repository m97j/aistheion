"""Deliver cached HF auth to one existing Colab kernel, without logging its value."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import uuid


def command(*args):
    result = subprocess.run(['colab', '--auth', 'oauth2', *args], capture_output=True, timeout=120)
    if result.returncode:
        # Third-party diagnostics can contain request details. Keep them out of
        # session logs for credential operations.
        raise RuntimeError('Colab credential operation failed; no request body logged')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session', required=True)
    parser.add_argument('--repo-id', required=True)
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,79}', args.session):
        parser.error('an explicit existing session name is required')
    from huggingface_hub import get_token
    token = get_token()
    if not token:
        raise RuntimeError('No cached HF token; complete interactive local login first')
    command('ls', '-s', args.session, '/content')
    remote_dir = '/content/.aistheion-secrets-' + uuid.uuid4().hex
    remote_ack = '/content/hf-auth-' + uuid.uuid4().hex + '.json'
    with tempfile.TemporaryDirectory(prefix='sm-hf-auth-') as temporary:
        root = Path(temporary)
        os.chmod(root, 0o700)
        setup = root/'setup.py'
        setup.write_text('from pathlib import Path\n'
                         f'Path({remote_dir!r}).mkdir(mode=0o700)\n', encoding='utf-8')
        command('exec', '-s', args.session, '--timeout', '60', '-f', str(setup))
        credential = root/'token'
        credential.write_text(token, encoding='utf-8')
        os.chmod(credential, 0o600)
        command('upload', '-s', args.session, str(credential), remote_dir+'/token')
        credential.unlink()
        del token
        accept = root/'accept.py'
        accept.write_text('import os\nfrom pathlib import Path\n'
                          f"p=Path({(remote_dir+'/token')!r})\n"
                          'p.chmod(0o600)\nos.environ["HF_TOKEN"]=p.read_text().strip()\np.unlink()\np.parent.rmdir()\n'
                          'from huggingface_hub import HfApi\n'
                          f'info=HfApi().repo_info({args.repo_id!r},repo_type="model")\n'
                          'assert info.private, "Checkpoint repository must be private"\n'
                          f'Path({remote_ack!r}).write_text({json.dumps({"authenticated": True, "private_repository": True})!r})\n',
                          encoding='utf-8')
        command('exec', '-s', args.session, '--timeout', '60', '-f', str(accept))
        status = root/'status.json'
        command('download', '-s', args.session, remote_ack, str(status))
        if json.loads(status.read_text()) != {'authenticated': True, 'private_repository': True}:
            raise RuntimeError('Remote HF authentication acknowledgement missing')
    print(json.dumps({'session': args.session, 'remote_hf_authenticated': True,
                      'repo_id': args.repo_id, 'token_logged': False}))


if __name__ == '__main__':
    main()
