from pathlib import Path
import shutil, subprocess
repo = Path('.').resolve()
out = repo / 'out'
out.mkdir(exist_ok=True)
for name, dest, skip_vendor in [('full', 'QW-Super-Golden-AI', False), ('distill', 'QW-Super-Golden-AI-Distill', True)]:
    root = Path('/tmp/stage') / name / dest
    if root.parent.exists():
        shutil.rmtree(root.parent)
    for p in sorted(repo.rglob('*')):
        rel = p.relative_to(repo)
        if '.git' in rel.parts or '.github' in rel.parts or 'out' == rel.parts[0] or '__pycache__' in rel.parts or p.suffix == '.pyc':
            continue
        if skip_vendor and rel.parts[:2] == ('ported', 'vendor'):
            continue
        if p.is_file():
            q = root / rel
            q.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, q)
    subprocess.run(
        ['tar', '--sort=name', '--mtime=UTC 2026-12-26', '--owner=0', '--group=0', '--numeric-owner',
         '-cf', str(out / f'{name}.tar'), '.'],
        cwd=Path('/tmp/stage') / name, check=True)

# ESD-like combined single-instance archive: full edition + distill edition (hardlinks share content)
import os
esd = Path('/tmp/stage/esd')
if esd.exists():
    shutil.rmtree(esd)
esd.mkdir(parents=True)
full_root = Path('/tmp/stage/full/QW-Super-Golden-AI')
dist_root = Path('/tmp/stage/distill/QW-Super-Golden-AI-Distill')
shutil.copytree(full_root, esd / 'QW-Super-Golden-AI')
for p in sorted(dist_root.rglob('*')):
    if p.is_file():
        rel = p.relative_to(dist_root)
        q = esd / 'QW-Super-Golden-AI-Distill' / rel
        q.parent.mkdir(parents=True, exist_ok=True)
        os.link(esd / 'QW-Super-Golden-AI' / rel, q)
subprocess.run(
    ['tar', '--sort=name', '--mtime=UTC 2026-12-26', '--owner=0', '--group=0', '--numeric-owner',
     '-cf', str(out / 'esd.tar'), 'QW-Super-Golden-AI', 'QW-Super-Golden-AI-Distill'],
    cwd=esd, check=True)
