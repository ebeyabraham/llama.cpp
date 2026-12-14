"""Exercise a real Aion GGUF through a locally spawned llama-server (stdlib only)."""
import argparse
import json
from pathlib import Path
import socket
import subprocess
import time
import urllib.error
import urllib.request


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--server', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--expect-unsupported', action='store_true')
    parser.add_argument('--tools', action='store_true', help='Also exercise an OpenAI tool call (no tool is executed).')
    args = parser.parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    command = [args.server, '-m', args.model, '--host', '127.0.0.1', '--port', str(port),
               '-ngl', '0', '-t', '4', '-tb', '4', '-c', '4096', '-np', '1',
               '--jinja', '--no-warmup', '--no-webui']
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def request(path, data=None):
        req = urllib.request.Request(f'http://127.0.0.1:{port}{path}',
            data=None if data is None else json.dumps(data).encode(),
            headers={'Content-Type': 'application/json'})
        with opener.open(req, timeout=600) as response:
            return json.load(response)

    evidence = {'command': command, 'model': str(Path(args.model).resolve()), 'tests': []}
    log_path = output.with_suffix('.server.log')
    with log_path.open('w', encoding='utf-8') as log:
        proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 180
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    log.flush()
                    text = log_path.read_text(encoding='utf-8', errors='replace')
                    if args.expect_unsupported:
                        assert 'unknown model architecture' in text.lower(), text[-4000:]
                        assert 'aion' in text.lower()
                        evidence['expected_rejection'] = True
                        evidence['returncode'] = proc.returncode
                        print('PASS: upstream rejects unsupported aion architecture', flush=True)
                        return
                    raise RuntimeError(f'Server exited {proc.returncode}: {text[-4000:]}')
                try:
                    if request('/health').get('status') == 'ok':
                        break
                except (OSError, urllib.error.URLError):
                    time.sleep(0.5)
            else:
                raise TimeoutError('Server did not become ready')
            assert not args.expect_unsupported, 'Upstream unexpectedly supports this model'
            evidence['health'] = request('/health')
            evidence['models'] = request('/v1/models')
            short = 'Extract the day from this note. Reply with only the day: The release meeting has moved from Tuesday to Friday.'
            result = request('/v1/chat/completions', {
                'messages': [{'role': 'user', 'content': short}],
                'temperature': 0, 'seed': 0, 'max_tokens': 32,
            })
            content = result['choices'][0]['message']['content']
            assert isinstance(content, str) and 'friday' in content.lower(), result
            assert result['choices'][0]['finish_reason'] == 'stop', result
            evidence['tests'].append({'name': 'short_chat_extraction', 'response': result})
            print('PASS: short chat extraction:', content, flush=True)
            filler = 'The archive contains ordinary notes about schedules and supplies. '
            long_prompt = ('The secret verification code is VIOLET. Remember this exact code.\n'
                + filler * 240
                + '\nWhat is the secret verification code given at the beginning? Reply with only the code.')
            result = request('/v1/chat/completions', {
                'messages': [{'role': 'user', 'content': long_prompt}],
                'temperature': 0, 'seed': 0, 'max_tokens': 32,
            })
            content = result['choices'][0]['message']['content']
            assert result['usage']['prompt_tokens'] > 2048, result['usage']
            assert result['usage']['prompt_tokens'] < 4096, result['usage']
            assert isinstance(content, str) and 'violet' in content.lower(), result
            assert result['choices'][0]['finish_reason'] == 'stop', result
            evidence['tests'].append({'name': 'retrieval_beyond_sliding_window', 'response': result})
            print('PASS: >2048-token retrieval:', content, result['usage'], flush=True)
            if args.tools:
                result = request('/v1/chat/completions', {
                    'messages': [{'role': 'user', 'content': 'Use get_weather to get the weather in Paris.'}],
                    'tools': [{'type': 'function', 'function': {
                        'name': 'get_weather', 'description': 'Get weather for a city.',
                        'parameters': {'type': 'object', 'properties': {'city': {'type': 'string'}}, 'required': ['city']},
                    }}],
                    'tool_choice': 'required', 'temperature': 0, 'seed': 0, 'max_tokens': 128,
                })
                evidence['tests'].append({'name': 'tool_call_no_execution', 'response': result})
                calls = result['choices'][0]['message'].get('tool_calls') or []
                assert len(calls) == 1, result
                assert calls[0]['function']['name'] == 'get_weather', result
                assert json.loads(calls[0]['function']['arguments'])['city'].lower() == 'paris', result
                print('PASS: tool call (not executed):', calls[0]['function'], flush=True)
            evidence['passed'] = True
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=15)
            output.write_text(json.dumps(evidence, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
