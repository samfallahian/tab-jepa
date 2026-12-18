"""Exercise the shell orchestration with stub model commands, without training."""

import csv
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
 p=Path(arg('--output-directory') if '--output-directory' in args else c['output']['directory'])
 p.mkdir(parents=True,exist_ok=True)
 (p/c['output']['checkpoint_name']).touch();(p/'holdout.csv').write_text('x\\n1\\n')
elif name == 'tabjepa-sample':
 assert Path(arg('--checkpoint')).exists()
 Path(arg('--output')).write_text('x\\n1\\n')
else:
 assert Path(arg('--checkpoint')).exists()
 if os.environ.get('FAIL_EVALUATE'): sys.exit(9)
 report={'aggregate':{'overall_quality':.9},'detection':{'roc_auc':.52},'warnings':[]}
 if os.environ.get('RESAMPLED'):
  report['aggregate']['overall_quality_resampled']=.91
  report['detection']['resampled']={'repeats':int(arg('--detection-repeats')),
                                    'roc_auc_mean':.53,'roc_auc_sd':.012}
 Path(arg('--output')).write_text(json.dumps(report))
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

    def run(*args, fail_evaluate=False, pythonpath=None, resampled=False):
        return subprocess.run(
            ['bash', str(root / 'scripts/run_benchmarks.sh'), '--datasets',
             'california_housing,magic_gamma', '--config-suffix', 'quality',
             '--fail-fast', *args], cwd=root, env={**env, **({'FAIL_EVALUATE': '1'}
             if fail_evaluate else {}), **({'RESAMPLED': '1'} if resampled else {}),
             **({'PYTHONPATH': str(pythonpath)}
             if pythonpath else {})}, capture_output=True, text=True, timeout=30, check=False,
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


def test_isolated_runs_preserve_weights_effective_config_and_postprocess_provenance(runner):
    root, run = runner
    output = root / 'isolated'
    result = run('--isolate-checkpoints', '--training-seed', '42', '--out', str(output))
    assert result.returncode == 0, result.stdout + result.stderr
    assert not (root / 'artifacts/california_housing-quality').exists()
    for dataset in ('california_housing', 'magic_gamma'):
        artifact = output / 'checkpoints' / dataset
        assert (artifact / 'selected.pt').exists()
        assert (artifact / 'holdout.csv').exists()
        saved = yaml.safe_load((output / 'configs' / f'{dataset}.yaml').read_text())
        assert saved['training']['seed'] == 42
        assert saved['output']['directory'] == str(artifact)
        assert Path(saved['data']['metadata_path']).is_absolute()
    manifest = (output / 'run.env').read_bytes()
    log = (output / 'logs/magic_gamma.log').read_bytes()
    assert 'scripts/run_benchmarks.sh' in (output / 'source.sha256').read_text()
    with (output / 'summary.csv').open() as handle:
        before = list(csv.DictReader(handle))
    # Current configs and encoder files are no longer needed to resample this run.
    shutil.rmtree(root / 'configs')
    result = run('--isolate-checkpoints', '--stage', 'postprocess', '--out', str(output))
    assert result.returncode == 0, result.stdout + result.stderr
    assert (output / 'run.env').read_bytes() == manifest
    assert (output / 'logs/magic_gamma.log').read_bytes().startswith(log)
    assert 'stage=postprocess' in (output / 'last-invocation.env').read_text()
    assert len([name for name, _ in calls(root) if name == 'tabjepa-train']) == 2
    with (output / 'summary.csv').open() as handle:
        after = list(csv.DictReader(handle))
    assert [(r['train_status'], r['train_seconds']) for r in after] == [
        (r['train_status'], r['train_seconds']) for r in before]
    result = run('--isolate-checkpoints', '--stage', 'evaluate', '--out', str(output))
    assert result.returncode == 0, result.stdout + result.stderr
    with (output / 'summary.csv').open() as handle:
        evaluated = list(csv.DictReader(handle))
    assert [(r['sample_status'], r['sample_seconds']) for r in evaluated] == [
        (r['sample_status'], r['sample_seconds']) for r in after]


@pytest.mark.parametrize('datasets, message', [
    ('california_housing,california_housing', 'Duplicate dataset'),
    (', ,', 'Nothing to run'),
])
def test_invalid_dataset_plan_does_not_start_or_create_outputs(runner, datasets, message):
    root, run = runner
    output = root / 'invalid-plan'
    result = run('--datasets', datasets, '--out', str(output))
    assert result.returncode == 2
    assert message in result.stderr
    assert not output.exists()
    assert not calls(root)


def test_isolated_training_rejects_reuse_before_modifying_anything(runner):
    root, run = runner
    output = root / 'keep'
    output.mkdir()
    (output / 'run.env').write_text('original')
    result = run('--isolate-checkpoints', '--out', str(output))
    assert result.returncode != 0
    assert 'new --out' in result.stderr
    assert not calls(root)
    assert (output / 'run.env').read_text() == 'original'
    result = run('--isolate-checkpoints', '--skip-existing', '--out', str(root / 'new'))
    assert result.returncode != 0
    assert not (root / 'new').exists()


def test_isolated_dry_run_routes_checkpoint_and_holdout_without_writing(runner):
    root, run = runner
    output = root / 'dry isolated'
    result = run('--isolate-checkpoints', '--training-seed', '42',
                 '--out', str(output), '--dry-run')
    assert result.returncode == 0, result.stdout + result.stderr
    commands = [shlex.split(line) for line in result.stdout.splitlines()
                if line.startswith('tabjepa-')]
    for command in commands:
        key = '--output-directory' if command[0] == 'tabjepa-train' else '--checkpoint'
        assert str(output / 'checkpoints') in command[command.index(key) + 1]
    assert not output.exists()
    assert not calls(root)


def test_refuses_entry_points_that_import_another_checkout(runner):
    root, run = runner
    package = Path(__file__).resolve().parents[1] / 'src/tabjepa'
    (root / 'src').mkdir()
    (root / 'src/tabjepa').symlink_to(package, target_is_directory=True)
    foreign = root.parent / 'other-checkout/src'
    (foreign / 'tabjepa').mkdir(parents=True)
    (foreign / 'tabjepa/__init__.py').touch()

    result = run('--out', str(root / 'output'), pythonpath=foreign)
    assert result.returncode != 0
    assert 'would not run this checkout' in result.stderr
    assert str(foreign / 'tabjepa') in result.stderr
    assert not calls(root)
    assert not (root / 'output').exists()

    result = run('--out', str(root / 'output'), pythonpath=root / 'src')
    assert result.returncode == 0, result.stdout + result.stderr
    manifest = (root / 'output/run.env').read_text()
    assert f'tabjepa_package={package}' in manifest


def _tree(directory):
    return {str(p.relative_to(directory)): p.read_bytes()
            for p in sorted(directory.rglob('*')) if p.is_file()}


def test_from_run_resamples_an_isolated_run_into_a_new_directory(runner):
    """`--from-run` is the way to try another sampler setting on an isolated run: it
    reads that run's checkpoints, holdout and archived config and writes everything
    to a new directory. Re-running postprocess on the run itself would overwrite it."""

    root, run = runner
    source = root / 'trained'
    result = run('--isolate-checkpoints', '--out', str(source))
    assert result.returncode == 0, result.stdout + result.stderr
    for dataset in ('california_housing', 'magic_gamma'):
        (source / 'checkpoints' / dataset / 'selected-final.pt').touch()
    before = _tree(source)
    (root / 'calls.jsonl').unlink()
    # The current configs are not needed: the archived ones are read.
    shutil.rmtree(root / 'configs')

    target = root / 'resampled'
    result = run('--from-run', str(source), '--stage', 'postprocess',
                 '--refinement-rounds', '4', '--out', str(target))
    assert result.returncode == 0, result.stdout + result.stderr
    assert _tree(source) == before
    assert [name for name, _ in calls(root)] == ['tabjepa-sample', 'tabjepa-evaluate'] * 2
    for name, args in calls(root):
        checkpoint = Path(args[args.index('--checkpoint') + 1])
        assert checkpoint.parent.parent == source / 'checkpoints'
        assert checkpoint.name == 'selected.pt'
        output = Path(args[args.index('--output') + 1])
        assert target in output.parents
        if name == 'tabjepa-sample':
            assert args[args.index('--refinement-rounds') + 1] == '4'
        else:
            holdout = Path(args[args.index('--real') + 1])
            assert holdout.parent.parent == source / 'checkpoints'
    manifest = (target / 'run.env').read_text()
    assert f'from_run={source}' in manifest and 'refinement_rounds=4' in manifest
    assert f'checkpoints from: `{source}`' in (target / 'summary.md').read_text()
    assert (target / 'configs/magic_gamma.yaml').exists()
    assert not (target / 'checkpoints').exists()

    # A named checkpoint file, as written by training.flow_checkpoint: both.
    (root / 'calls.jsonl').unlink()
    final = root / 'final'
    result = run('--from-run', str(source), '--stage', 'postprocess',
                 '--checkpoint-name', 'selected-final.pt', '--out', str(final))
    assert result.returncode == 0, result.stdout + result.stderr
    assert all(args[args.index('--checkpoint') + 1].endswith('/selected-final.pt')
               for _, args in calls(root))
    assert 'checkpoint_name=selected-final.pt' in (final / 'run.env').read_text()
    assert _tree(source) == before


@pytest.mark.parametrize('arguments, message', [
    (('--from-run', 'SOURCE'), 'requires --stage postprocess'),
    (('--from-run', 'SOURCE', '--stage', 'postprocess', '--isolate-checkpoints'),
     'drop --isolate-checkpoints'),
    (('--checkpoint-name', 'other.pt', '--stage', 'postprocess'), 'requires --from-run'),
    (('--from-run', 'SOURCE', '--stage', 'postprocess', '--checkpoint-name', '../x.pt'),
     'file name, not a path'),
    (('--from-run', 'EMPTY', '--stage', 'postprocess'), 'made with --isolate-checkpoints'),
    (('--from-run', 'SOURCE', '--stage', 'postprocess', '--out', 'SOURCE'), 'same directory'),
    (('--from-run', 'SOURCE', '--stage', 'postprocess', '--checkpoint-name', 'absent.pt'),
     'No checkpoint for california_housing'),
    (('--detection-repeats', '0'), 'positive integer'),
])
def test_from_run_misuse_fails_before_anything_runs(runner, arguments, message):
    root, run = runner
    source = root / 'trained'
    assert run('--isolate-checkpoints', '--out', str(source)).returncode == 0
    (root / 'empty').mkdir()
    before = _tree(source)
    (root / 'calls.jsonl').unlink()
    resolved = [str(source) if a == 'SOURCE' else str(root / 'empty') if a == 'EMPTY' else a
                for a in arguments]
    if '--out' not in resolved:
        resolved += ['--out', str(root / 'never')]
    result = run(*resolved)
    assert result.returncode != 0
    assert message in result.stderr
    assert not calls(root)
    assert not (root / 'never').exists()
    assert _tree(source) == before


def test_detection_repeats_reach_the_evaluator_and_the_summary(runner):
    root, run = runner
    old_header = '| Dataset | Status | Overall | Univariate | Assoc | Detect AUC | Utility |'

    plain = root / 'plain'
    result = run('--out', str(plain), '--detection-repeats', '1')
    assert result.returncode == 0, result.stdout + result.stderr
    assert [args[args.index('--detection-repeats') + 1]
            for name, args in calls(root) if name == 'tabjepa-evaluate'] == ['1', '1']
    # Without repeated draws the table is the one every earlier run has.
    assert old_header in (plain / 'summary.md').read_text()
    assert 'AUC mean' not in (plain / 'summary.md').read_text()

    (root / 'calls.jsonl').unlink()
    repeated = root / 'repeated'
    result = run('--out', str(repeated), resampled=True)
    assert result.returncode == 0, result.stdout + result.stderr
    evaluations = [args for name, args in calls(root) if name == 'tabjepa-evaluate']
    assert [args[args.index('--detection-repeats') + 1] for args in evaluations] == ['20', '20']
    assert 'detection_repeats=20' in (repeated / 'run.env').read_text()
    summary = (repeated / 'summary.md').read_text()
    assert '| Detect AUC | AUC mean ± sd | Overall (mean AUC) | Utility |' in summary
    assert '| 0.5200 | 0.5300 ± 0.0120 | 0.9100 |' in summary
    assert 'on 20 draws' in summary
    with (repeated / 'summary.csv').open() as handle:
        rows = list(csv.DictReader(handle))
        columns = rows[0].keys()
    # New columns are appended; the old ones keep their positions.
    assert list(columns)[21:25] == ['roc_auc_mean', 'roc_auc_sd', 'detection_repeats',
                                  'overall_resampled']
    assert list(columns)[:3] == ['dataset', 'train_status', 'train_seconds']
    assert [(r['roc_auc'], r['roc_auc_mean'], r['overall_resampled']) for r in rows] == [
        ('0.52', '0.53', '0.91')] * 2


def test_from_run_reaches_parallel_workers(runner):
    """With --gpus the work is done by re-invoked workers; they must be told where the
    checkpoints are, or each would look in the new run directory and find none."""

    if shutil.which('flock') is None:
        pytest.skip('flock is not installed; the runner falls back to the sequential path')
    root, run = runner
    source = root / 'trained'
    assert run('--isolate-checkpoints', '--out', str(source)).returncode == 0
    for dataset in ('california_housing', 'magic_gamma'):
        (source / 'checkpoints' / dataset / 'selected-final.pt').touch()
    before = _tree(source)
    (root / 'calls.jsonl').unlink()

    target = root / 'parallel'
    result = run('--from-run', str(source), '--stage', 'postprocess', '--gpus', '0,1',
                 '--checkpoint-name', 'selected-final.pt', '--out', str(target))
    assert result.returncode == 0, result.stdout + result.stderr
    assert sorted(name for name, _ in calls(root)) == (
        ['tabjepa-evaluate'] * 2 + ['tabjepa-sample'] * 2)
    for _, args in calls(root):
        checkpoint = Path(args[args.index('--checkpoint') + 1])
        assert checkpoint.parent.parent == source / 'checkpoints'
        assert checkpoint.name == 'selected-final.pt'
    assert _tree(source) == before
    with (target / 'summary.csv').open() as handle:
        assert [row['evaluate_status'] for row in csv.DictReader(handle)] == ['ok', 'ok']


@pytest.mark.parametrize("sampler", ["flow", "matching"])
def test_rescore_relocated_run_without_sampling_or_mutating_source(runner, sampler):
    root, run = runner
    source, target = root / "trained", root / "rescored"
    assert run("--isolate-checkpoints", "--sampler", sampler, "--out", str(source)).returncode == 0
    for path in [source / "run.env", *source.glob("configs/*.yaml")]:
        path.write_text(path.read_text().replace(str(root), "/old/linux/repo"))
    before = _tree(source)
    (root / "calls.jsonl").unlink()
    result = run("--stage", "evaluate", "--from-run", str(source), "--out", str(target))
    assert result.returncode == 0, result.stdout + result.stderr
    assert _tree(source) == before
    assert [name for name, _ in calls(root)] == ["tabjepa-evaluate"] * 2
    if sampler == "matching":
        assert "bootstrap=0" in (target / "run.env").read_text()
    for _, args in calls(root):
        assert args[args.index("--sampler") + 1] == sampler
        assert args[args.index("--source-csv") + 1] == str(root / "data.csv")
        assert Path(args[args.index("--generated") + 1]).parent == target / "synthetic"
    assert _tree(target / "synthetic") == _tree(source / "synthetic")


def test_matching_forwards_verified_inputs_and_rejects_flow_options(runner):
    root, run = runner
    result = run("--sampler", "matching", "--out", str(root / "matching"))
    assert result.returncode == 0, result.stdout + result.stderr
    for name, args in calls(root):
        if name != "tabjepa-train":
            assert args[args.index("--sampler") + 1] == "matching"
            assert args[args.index("--source-csv") + 1] == str(root / "data.csv")
            assert args[args.index("--metadata") + 1] == str(root / "meta.yaml")
    assert run("--sampler", "matching", "--flow-steps", "4").returncode == 2
