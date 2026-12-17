"""Offline reports from immutable current run records.

--output-dir is the exact final report directory and cannot combine with --name.
Without it, outputs go under reports/NAME (or report-time UTC timestamp).
Overwrite is restricted to directories created by this report format.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import tempfile
import uuid

# From a source checkout, use the same local package as the benchmark CLI.
sys.path.insert(0,str(Path(__file__).resolve().parents[1] / "src"))

from evaluation.reporting.loader import load_campaign, snapshot
from evaluation.reporting.aggregate import build_report
from evaluation.reporting.tables import write_csv
from evaluation.reporting.aggregate import FORMAT
from evaluation.reporting.compare import compare_reports
from evaluation.reporting.render import render

FILES = {'report.html','summary.json','per_requirement.csv','per_constraint.csv','per_agent.csv','discrepancies.csv','manifest.json'}


def _dump(path, value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def _target(args, now):
    if args.output_dir is not None:
        if args.name:
            raise ValueError('--output-dir is an exact destination; use it without --name')
        target = args.output_dir
    else:
        if args.name and not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', args.name):
            raise ValueError('--name must be a simple directory name without traversal')
        name = args.name or now.strftime('%Y-%m-%d_%H-%M-%S')
        target = Path('reports') / name
        if not args.name and not args.overwrite:
            index = 2
            while target.exists():
                target = Path('reports') / f'{name}-{index}'
                index += 1
    # Resolve only after rejecting symlinks in existing output path components.
    if any(p.is_symlink() for p in (target,*target.parents)):
        raise ValueError('Output may not follow symlinks')
    return target.resolve()


def _replaceable(target):
    if not target.is_dir() or target.is_symlink():
        return False
    try:
        meta = json.loads((target / 'manifest.json').read_text(encoding='utf-8'))
    except (OSError,ValueError):
        return False
    return meta.get('format')==FORMAT and {p.name for p in target.iterdir()}==FILES and all(
        p.is_file() and not p.is_symlink() for p in target.iterdir())


def generate(args):
    now = datetime.now(timezone.utc)
    sources = [Path(p).resolve() for p in ([args.input] if args.input else args.compare)]
    if len(set(sources)) != len(sources):
        raise ValueError('Comparison input directories must be distinct')
    target = _target(args,now)
    for source in sources:
        if target.is_relative_to(source) or source.is_relative_to(target):
            raise ValueError('Output must be separate from every input (neither ancestor nor descendant)')
    if target.exists() and (not args.overwrite or not _replaceable(target)):
        raise ValueError('Output exists; --overwrite requires a complete directory produced by this reporter')
    before = {str(source):snapshot(source) for source in sources}
    campaigns = [load_campaign(source) for source in sources]
    reports = [build_report(c) for c in campaigns]
    for r in reports:
        r['identity']['report_generated_at'] = now.isoformat()
    if args.compare:
        comparisons = []
        for current in reports[1:]:
            comparison = compare_reports(current,reports[0])
            comparisons.append(comparison)
        report = dict(format=FORMAT,campaigns=reports,comparisons=comparisons)
    else:
        report = reports[0]
    target.parent.mkdir(parents=True,exist_ok=True)
    lock = target.with_name('.'+target.name+'.lock')
    # Exclusive sibling lock protects competing invocations of this writer.
    with lock.open('x'):
        pass
    stage, backup = None, None
    try:
        if target.exists() and (not args.overwrite or not _replaceable(target)):
            raise ValueError('Output collision')
        stage = Path(tempfile.mkdtemp(prefix='.'+target.name+'.staging-',dir=target.parent))
        _dump(stage/'summary.json',report)
        for key,fields in [('per_requirement',('case_id','population','status','operational_status')),
                           ('per_constraint',('case_id','constraint_id')),
                           ('per_agent',('case_id','agent','unit')),
                           ('discrepancies',('case_id','family','classification','source'))]:
            rows = [dict(campaign_index=index,**row) for index,r in enumerate(reports) for row in r[key]]
            write_csv(stage/(key+'.csv'),rows,fields=('campaign_index',*fields))
        (stage/'report.html').write_text(render(report),encoding='utf-8')
        versions = {str(p.relative_to(Path(__file__).parent)):hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in [Path(__file__),*sorted((Path(__file__).parent/'reporting').glob('*.py')),
                              *sorted((Path(__file__).parent/'metrics').rglob('*.py'))]}
        _dump(stage/'manifest.json',dict(format=FORMAT,generated_at=now.isoformat(),timezone='UTC',
            inputs=before,report_code_sha256=versions,persistence='text2shacl-run-record/1',
            artifacts_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(stage.iterdir())},
            identities=[r['identity'] for r in reports],contracts=[r['contracts'] for r in reports],
            evaluators=[r['official']['evaluator'] for r in reports],
            limitations=[r['limitations'] for r in reports],warnings=[r['warnings'] for r in reports]))
        if any(snapshot(source)!=before[str(source)] for source in sources):
            raise ValueError('Inputs changed while reporting; promotion refused')
        if target.exists():
            backup = target.with_name('.'+target.name+'.backup-'+uuid.uuid4().hex)
            target.rename(backup)
        try:
            stage.rename(target)
            stage = None
        except BaseException:
            if backup is not None:
                backup.rename(target)
                backup = None
            raise
        if backup is not None:
            shutil.rmtree(backup)
            backup = None
    finally:
        if stage is not None:
            shutil.rmtree(stage)
        lock.unlink()
    return target


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--input',type=Path,help='One current run directory')
    group.add_argument('--compare',nargs='+',type=Path,help='Two or more current run directories; first is reference')
    parser.add_argument('--name',help='Name below reports/ (default: report-time UTC timestamp)')
    parser.add_argument('--output-dir',type=Path,help='Exact destination directory; excludes --name')
    parser.add_argument('--overwrite',action='store_true',help='Replace an existing report from this writer')
    args = parser.parse_args(argv)
    if args.compare is not None and len(args.compare)<2:
        parser.error('--compare needs at least two input runs')
    try:
        target = generate(args)
    except (OSError,ValueError,TypeError,KeyError) as exc:
        print(f'error: {exc}',file=sys.stderr)
        return 2
    print(f'report: {target}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
