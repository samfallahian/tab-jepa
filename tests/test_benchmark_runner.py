"""Exercise the shell orchestration with stub model commands, without training."""

import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml


@pytest.fixture
def runner(tmp_path):
    root = tmp_path / 'repo'
    (root / 'scripts').mkdir(parents=True)
    (root / 'configs').mkdir()
    (root / 'bin').mkdir()
    shutil.copy(Path(__file__).resolve().parents[1] / 'scripts/run_benchmarks.sh', root / 'scripts')
    (root / 'meta.yaml').write_text('{}')
    (root / 'data.csv').write_text('x\n1\n')
    for dataset in ('california_housing', 'magic_gamma'):
        source = root / f'{dataset}-encoder.pt'
        source.touch()
        config = {'data': {'metadata_path': 'meta.yaml', 'csv_path': 'data.csv'},
                  'output': {'directory': f'artifacts/{dataset}-quality',
                             'checkpoint_name': 'selected.pt'},
                  'flow_source_checkpoint': str(source)}
        (root / f'configs/{dataset}-quality.yaml').write_text(yaml.safe_dump(config))
    stub = '''import json, os, sys
from pathlib import Path
import yaml
args=sys.argv[1:]; name=Path(sys.argv[0]).name
with open(os.environ['CALL_LOG'], 'a') as f: f.write(json.dumps([name, args])+'\\n')
def arg(key): return args[args.index(key)+1]
if name == 'tabjepa-train':
 c=yaml.safe_load(Path(arg('--config')).read_text())
 assert arg('--flow-from-checkpoint') == c['flow_source_checkpoint']
 p=Path(c['output']['directory']);p.mkdir(parents=True,exist_ok=True)
 (p/c['output']['checkpoint_name']).touch();(p/'holdout.csv').write_text('x\\n1\\n')
elif name == 'tabjepa-sample':
 assert Path(arg('--checkpoint')).exists()
 Path(arg('--output')).write_text('x\\n1\\n')
else:
 assert Path(arg('--checkpoint')).exists()
 if os.environ.get('FAIL_EVALUATE'): sys.exit(9)
 Path(arg('--output')).write_text(json.dumps({'aggregate':{'overall_quality':.9},'warnings':[]}))
'''
    for name in ('tabjepa-train', 'tabjepa-sample', 'tabjepa-evaluate'):
        p = root / 'bin' / name
        p.write_text(f'#!{sys.executable}\n' + stub)
        p.chmod(0o755)
    python = root / 'bin/python3'
    python.write_text('#!/bin/sh\nexec ' + shlex.quote(sys.executable) + ' \"$@\"\n')
    python.chmod(0o755)
    env = {**os.environ, 'PATH': f"{root / 'bin'}:{os.environ['PATH']}",
           'CALL_LOG': str(root / 'calls.jsonl')}

    def run(*args, fail_evaluate=False):
        return subprocess.run(
            ['bash', str(root / 'scripts/run_benchmarks.sh'), '--datasets',
             'california_housing,magic_gamma', '--config-suffix', 'quality',
             '--fail-fast', *args], cwd=root, env={**env, **({'FAIL_EVALUATE': '1'}
             if fail_evaluate else {})}, capture_output=True, text=True, timeout=30, check=False,
        )

    return root, run


def calls(root):
    path = root / 'calls.jsonl'
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def test_quality_run_uses_encoder_and_configured_checkpoint(runner):
    root, run = runner
    output = root.parent / 'external output'
    result = run('--out', str(output))
    assert result.returncode == 0, result.stdout + result.stderr
    assert [name for name, _ in calls(root)] == [
        'tabjepa-train', 'tabjepa-sample', 'tabjepa-evaluate'] * 2
    for name, args in calls(root):
        if name == 'tabjepa-train':
            assert '--flow-from-checkpoint' in args
        else:
            assert args[args.index('--checkpoint') + 1].endswith('/selected.pt')
    assert (output / 'summary.csv').exists()
    assert (output / 'eval/magic_gamma.json').exists()
    assert (root / 'artifacts/runs/latest').resolve() == output


def test_dry_run_preserves_existing_output(runner):
    root, run = runner
    output = root / 'existing'
    output.mkdir()
    for name in ('run.log', 'status.tsv', 'run.env'):
        (output / name).write_text('keep me')
    result = run('--out', str(output), '--dry-run')
    assert result.returncode == 0, result.stdout + result.stderr
    assert '--flow-from-checkpoint' in result.stdout
    assert not calls(root)
    assert sorted(p.name for p in output.iterdir()) == ['run.env', 'run.log', 'status.tsv']
    assert all(p.read_text() == 'keep me' for p in output.iterdir())
    assert not (root / 'artifacts').exists()


def test_missing_source_fails_before_any_training(runner):
    root, run = runner
    (root / 'magic_gamma-encoder.pt').unlink()
    result = run('--out', str(root / 'output'))
    assert result.returncode != 0
    assert 'Missing flow source checkpoint for magic_gamma' in result.stderr
    assert not calls(root)
    assert not (root / 'output').exists()


def test_postprocess_never_trains_and_passes_zero_refinement(runner):
    root, run = runner
    for dataset in ('california_housing', 'magic_gamma'):
        p = root / f'artifacts/{dataset}-quality'
        p.mkdir(parents=True)
        (p / 'selected.pt').touch()
        (p / 'holdout.csv').write_text('x\n1\n')
        (root / f'{dataset}-encoder.pt').unlink()
    result = run('--stage', 'postprocess', '--refinement-rounds', '0',
                 '--out', str(root / 'output'))
    assert result.returncode == 0, result.stdout + result.stderr
    assert [name for name, _ in calls(root)] == ['tabjepa-sample', 'tabjepa-evaluate'] * 2
    for name, args in calls(root):
        if name == 'tabjepa-sample':
            assert args[args.index('--refinement-rounds') + 1] == '0'


def test_postprocess_missing_checkpoint_does_not_fall_back_to_training(runner):
    root, run = runner
    result = run('--stage', 'postprocess', '--out', str(root / 'output'))
    assert result.returncode != 0
    assert 'no checkpoint' in result.stdout
    assert not calls(root)


def test_evaluation_retry_keeps_quality_suffix(runner):
    root, run = runner
    result = run('--out', str(root / 'output'), fail_evaluate=True)
    assert result.returncode != 0
    retry = next(line for line in result.stdout.splitlines()
                 if 'scripts/run_benchmarks.sh --datasets' in line)
    assert '--config-suffix quality' in retry
    assert '--stage evaluate' in retry


def test_training_seed_override_is_separate_and_configs_are_saved(runner):
    root, run = runner
    result = run('--training-seed', '123', '--seed', '17', '--out', str(root / 'output'))
    assert result.returncode == 0, result.stdout + result.stderr
    for name, args in calls(root):
        if name == 'tabjepa-train':
            assert args[args.index('--training-seed') + 1] == '123'
        else:
            assert args[args.index('--seed') + 1] == '17'
    assert 'training_seed=123' in (root / 'output/run.env').read_text()
    assert (root / 'output/configs/magic_gamma.yaml').exists()
