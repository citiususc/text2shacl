"""Exercise real source guards against a temporary mutated copy, keeping src read-only."""
from tests.support.paths import ROOT as TEST_ROOT
from contextlib import contextmanager
import builtins
import io
from pathlib import Path
import tempfile
from unittest.mock import patch

ROOT = TEST_ROOT


@contextmanager
def temporary_source_import(relative, statement):
    target = ROOT / 'src' / 'text2shacl' / relative
    read_text = Path.read_text
    original_open = builtins.open
    with tempfile.TemporaryDirectory(prefix='source-mutation-') as tmp:
        mutant = Path(tmp) / target.name
        mutant.write_text(read_text(target, encoding='utf-8') + '\n' + statement + '\n')
        def redirected_text(path, *args, **kwargs):
            return read_text(mutant if Path(path).absolute() == target else path, *args, **kwargs)
        def redirected_open(path, mode='r', *args, **kwargs):
            if isinstance(path, (str, bytes, Path)) and Path(path).absolute() == target and mode in ('r', 'rt'):
                return io.StringIO(read_text(mutant, encoding='utf-8'))
            return original_open(path, mode, *args, **kwargs)
        with patch.object(Path, 'read_text', redirected_text), patch.object(builtins, 'open', redirected_open):
            yield mutant
