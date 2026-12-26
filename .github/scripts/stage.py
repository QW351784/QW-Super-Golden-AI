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
