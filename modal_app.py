"""Run the pass@k study on a Modal A10G and collect the results.

    python modal_app.py start [--smoke]     # deploy, start in the background, exit
    python modal_app.py status [--smoke]    # state, progress, and results into runs/
    python modal_app.py stop                # cancel whatever is running
"""

import argparse
import io
import subprocess
import sys
import time
from pathlib import Path

import modal

ROOT = Path(__file__).parent
NAMES = {False: 'passk', True: 'passk-smoke'}

image = (modal.Image.debian_slim(python_version='3.12')
         .uv_pip_install(requirements=[str(ROOT / 'requirements' / 'passk.txt')], uv_version='0.13.4')
         .env({'HF_HOME': '/vol/hf', 'PYTHONUNBUFFERED': '1'})
         .add_local_dir(ROOT / 'passk', '/root/passk', ignore=['**/__pycache__']))
app = modal.App('passk', image=image)
runs = modal.Volume.from_name('passk-runs', create_if_missing=True, version=2)
hf_cache = modal.Volume.from_name('passk-hf', create_if_missing=True, version=2)


# Timeouts and lost containers are retried, and run.py carries on from what is on the volume.
# An error in run.py would only repeat, so its exit code is returned rather than raised.
@app.function(gpu='A10G', cpu=4, memory=16384, timeout=24 * 60 * 60, single_use_containers=True,
              max_containers=1, volumes={'/vol/runs': runs, '/vol/hf': hf_cache},
              retries=modal.Retries(max_retries=3, initial_delay=0.0, backoff_coefficient=1.0))
def study(smoke):
    out = Path('/vol/runs') / NAMES[smoke]
    out.mkdir(parents=True, exist_ok=True)
    started = committed = time.time()
    with open(out / 'run.log', 'a', encoding='utf-8') as log:
        def say(line):
            print(line, end='', flush=True)
            log.write(line)
            log.flush()

        say(f'## attempt started {time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())}\n')
        command = [sys.executable, '/root/passk/run.py', '--output', str(out)]
        process = subprocess.Popen(command + ['--smoke'] * smoke, text=True, errors='replace',
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        for line in process.stdout:
            say(line)
            if line.startswith('==') or time.time() - committed > 300:
                runs.commit()
                committed = time.time()
        code = process.wait()
        outcome = f'failed with exit code {code}' if code else 'finished'
        say(f'## attempt {outcome} after {(time.time() - started) / 3600:.2f} hours on the A10G\n')
    runs.commit()
    return code


def last_call(name):
    try:
        call_id = b''.join(runs.read_file(f'{name}/call_id')).decode()
    except FileNotFoundError:
        return None
    return modal.FunctionCall.from_id(call_id)


def state(name):
    """What became of the last call started for this run."""
    call = last_call(name)
    if call is None:
        return 'never started'
    try:
        code = call.get(timeout=0)
    except TimeoutError:
        return 'running'
    except modal.exception.OutputExpiredError:
        return 'over (Modal no longer keeps its result)'
    except Exception as error:
        return f'failed: {error!r}'
    return f'failed with exit code {code}' if code else 'finished'


def start(smoke):
    busy = [name for name in NAMES.values() if state(name) == 'running']
    if busy:
        sys.exit(f'Not starting: {busy[0]} is still running.')
    with modal.enable_output():
        app.deploy()
    call = modal.Function.from_name('passk', 'study').spawn(smoke)
    with runs.batch_upload(force=True) as batch:
        batch.put_file(io.BytesIO(call.object_id.encode()), f'{NAMES[smoke]}/call_id')
    print(f'Started {NAMES[smoke]} ({call.object_id}). It runs on Modal; this computer can go offline.')


def status(smoke):
    name = NAMES[smoke]
    try:
        files = [entry.path for entry in runs.iterdir(name)
                 if entry.type == modal.volume.FileEntryType.FILE]
    except FileNotFoundError:
        files = []
    for path in files:
        if '/checkpoints/' not in path and not path.endswith('.safetensors'):
            local = Path('runs') / path
            local.parent.mkdir(parents=True, exist_ok=True)
            local.write_bytes(b''.join(runs.read_file(path)))

    print(f'{name}: {state(name)}')
    log = Path('runs') / name / 'run.log'
    if f'{name}/run.log' in files:
        lines = log.read_text(encoding='utf-8').splitlines()
        print('\nStages and attempts:', *[x for x in lines if x.startswith(('==', '##'))], sep='\n')
        print('\nEnd of the log:', *lines[-30:], sep='\n')
    if f'{name}/report.md' in files:
        print('\nReport:\n', (Path('runs') / name / 'report.md').read_text(encoding='utf-8'), sep='\n')


def stop(smoke):
    for name in NAMES.values():
        if state(name) == 'running':
            last_call(name).cancel(terminate_containers=True)
            print(f'Cancelled {name}.')


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('action', choices=('start', 'status', 'stop'))
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    {'start': start, 'status': status, 'stop': stop}[args.action](args.smoke)


if __name__ == '__main__':
    main()
