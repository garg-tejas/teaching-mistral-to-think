"""Run the pass@k study on Modal A10Gs, one per arm, and collect the results.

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
# Each part has its own container. The pool starts the two arms that train on it.
PARTS = ('pool', 'base', 'grpo', 'gspo')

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
              max_containers=3, volumes={'/vol/runs': runs, '/vol/hf': hf_cache},
              retries=modal.Retries(max_retries=3, initial_delay=0.0, backoff_coefficient=1.0))
def study(name, smoke, part):
    out = Path('/vol/runs') / name
    started = committed = time.time()
    with open(out / f'{part}.log', 'a', encoding='utf-8') as log:
        def say(line):
            print(line, end='', flush=True)
            log.write(line)
            log.flush()

        say(f'## attempt started {time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())}\n')
        command = [sys.executable, '/root/passk/run.py', '--output', str(out), '--part', part]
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
    if part == 'pool' and not code:
        for arm in ('grpo', 'gspo'):
            call_id = out / 'calls' / arm
            if not call_id.exists():  # a retry must not start an arm twice
                call_id.write_text(study.spawn(name, smoke, arm).object_id)
                runs.commit()
    return code


def last_call(name, part):
    try:
        call_id = b''.join(runs.read_file(f'{name}/calls/{part}')).decode()
    except FileNotFoundError:
        return None
    return modal.FunctionCall.from_id(call_id)


def state(name, part):
    """What became of the last call started for this part of the run."""
    call = last_call(name, part)
    if call is None:
        return 'not started'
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
    busy = [f'{name} {part}' for name in NAMES.values() for part in PARTS if state(name, part) == 'running']
    if busy:
        sys.exit(f'Not starting: {", ".join(busy)} still running.')
    with modal.enable_output():
        app.deploy()
    name = NAMES[smoke]
    try:
        runs.remove_file(f'{name}/calls', recursive=True)
    except FileNotFoundError:
        pass
    study_function = modal.Function.from_name('passk', 'study')
    # The run's directory must exist before a container mounts the volume.
    with runs.batch_upload(force=True) as batch:
        batch.put_file(io.BytesIO(b''), f'{name}/calls/.started')
    for part in ('pool', 'base'):
        call = study_function.spawn(name, smoke, part)
        with runs.batch_upload(force=True) as batch:
            batch.put_file(io.BytesIO(call.object_id.encode()), f'{name}/calls/{part}')
        print(f'Started {name} {part} ({call.object_id}).')
    print('GRPO and GSPO start when the pool is ready. It runs on Modal; this computer can go offline.')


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

    for part in PARTS:
        print(f'{name} {part}: {state(name, part)}')
    for part in PARTS:
        if f'{name}/{part}.log' in files:
            lines = (Path('runs') / name / f'{part}.log').read_text(encoding='utf-8').splitlines()
            print(f'\n{part}, stages and attempts:', *[x for x in lines if x.startswith(('==', '##'))], sep='\n')
            print(f'\n{part}, end of the log:', *lines[-10:], sep='\n')
    if sum(path.startswith(f'{name}/eval/') and path.endswith('.jsonl') for path in files) == 9:
        print('\nReport:\n', flush=True)
        subprocess.run([sys.executable, str(ROOT / 'passk' / 'report.py'), str(Path('runs') / name)], check=True)


def stop(smoke):
    for name in NAMES.values():
        for part in PARTS:  # the pool first, so that it cannot start the arms afterwards
            if state(name, part) == 'running':
                last_call(name, part).cancel(terminate_containers=True)
                print(f'Cancelled {name} {part}.')


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('action', choices=('start', 'status', 'stop'))
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    {'start': start, 'status': status, 'stop': stop}[args.action](args.smoke)


if __name__ == '__main__':
    main()
