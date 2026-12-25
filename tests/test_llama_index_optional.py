"""Import isolation works whether or not the optional dependency is installed."""

import subprocess
import sys


def test_optional_import_message():
    script = """
import sys
class BlockLlamaIndex:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "llama_index" or fullname.startswith("llama_index."):
            raise ModuleNotFoundError("blocked optional dependency")
sys.meta_path.insert(0, BlockLlamaIndex())
import memwell_client
assert "llama_index" not in sys.modules
try:
    import memwell_client.llama_index
except ImportError as exc:
    assert "memwell-client[llama-index]" in str(exc)
else:
    raise AssertionError("optional adapter import should fail")
"""
    subprocess.run([sys.executable, "-c", script], check=True)
