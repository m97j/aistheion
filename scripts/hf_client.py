"""Interactive HF login and read-only access checks without credential output."""
import argparse
import getpass
import json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('login', 'status'))
    parser.add_argument('--repo-id')
    args = parser.parse_args()
    from huggingface_hub import HfApi, get_token, login

    if args.mode == 'login':
        token = getpass.getpass('HF access token (hidden input): ').strip()
        if not token.startswith('hf_') or len(token) < 10:
            print('Login failed: enter a complete Hugging Face access token from https://huggingface.co/settings/tokens')
            return 2
        try:
            login(token=token, add_to_git_credential=False)
        except Exception as exc:
            status = getattr(getattr(exc, 'response', None), 'status_code', None)
            print(json.dumps({'authenticated': False, 'http_status': status,
                              'error': 'HF rejected authentication or the network request failed; token was not logged.'}))
            return 2
        finally:
            del token
    if not get_token():
        print(json.dumps({'authenticated': False, 'reason': 'no_cached_token'}))
        return 2
    api = HfApi()
    try:
        identity = api.whoami()
    except Exception as exc:
        status = getattr(getattr(exc, 'response', None), 'status_code', None)
        print(json.dumps({'authenticated': False, 'http_status': status}))
        return 2
    result = {'authenticated': True, 'account': identity.get('name'),
              'write_upload_tested': False, 'repository_created': False}
    if args.repo_id:
        try:
            info = api.repo_info(repo_id=args.repo_id, repo_type='model')
            result['repository'] = {'id': info.id, 'readable': True, 'private': info.private}
        except Exception as exc:
            status = getattr(getattr(exc, 'response', None), 'status_code', None)
            result['repository'] = {'id': args.repo_id, 'readable': False, 'http_status': status,
                                    'reason': 'missing, unauthorized, or unavailable; no creation attempted'}
    print(json.dumps(result, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
