"""Pin the WS-option dependencies without checking out another branch."""
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'experiments' / 'ws_source'
REV = '304b50485b846c252928e48a67b03c5a154b9de9'
FILES = [
    'DSR/Agent.py', 'DSR/Env.py', 'DSR/Network.py', 'DSR/ReplayBuffer.py',
    'DSR/readme.md', 'lexlaw/__init__.py', 'lexlaw/envs/__init__.py',
    'lexlaw/envs/dsr.py', 'RPP/graph_encoder.py',
]


def prepare():
    for name in FILES:
        data = subprocess.check_output(['git', 'show', REV + ':' + name], cwd=ROOT)
        dest = SRC / name
        if dest.exists():
            if dest.read_bytes() != data:
                raise ValueError(f'Local edits in {dest}. Refusing to overwrite.')
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    print('Verified', len(FILES), 'files from', REV)


if __name__ == '__main__':
    prepare()
