from pathlib import Path
from dmc_thesis.phase5m_v19 import sha256_file

def test_sha256_file(tmp_path):
    p=tmp_path/"x.txt"; p.write_text("abc",encoding="utf-8")
    assert sha256_file(p)=="ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
