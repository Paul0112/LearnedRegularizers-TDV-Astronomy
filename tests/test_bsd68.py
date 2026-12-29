"""BSD68 is not in git: datasets/bsd68.py downloads it, and without it the evaluation says so."""
import io
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import tdv.datasets
from datasets import bsd68


def with_fake_download(content, f):
    before = bsd68.urllib.request.urlopen, bsd68.HUELLA
    bsd68.urllib.request.urlopen = lambda url, timeout: io.BytesIO(content(url))
    try:
        return f()
    finally:
        bsd68.urllib.request.urlopen, bsd68.HUELLA = before


def test_downloads_the_68_images():
    with tempfile.TemporaryDirectory() as d:
        def run():
            bsd68.HUELLA = bsd68.huella({n: n.encode() for n in bsd68.NOMBRES})
            bsd68.descarga(Path(d) / "BSD68")
        with_fake_download(lambda url: Path(url).stem.encode(), run)
        files = sorted((Path(d) / "BSD68").iterdir())
        assert len(files) == 68 and all(f.read_bytes() == f.stem.encode() for f in files)


def test_a_different_image_writes_nothing():
    with tempfile.TemporaryDirectory() as d:
        try:
            with_fake_download(lambda url: b"another image", lambda: bsd68.descarga(Path(d) / "BSD68"))
        except SystemExit as e:
            assert "BSD68" in str(e)
        else:
            raise AssertionError("it accepted images that are not those of BSD68")
        assert not (Path(d) / "BSD68").exists()


def test_without_the_images_it_says_how_to_get_them():
    before = tdv.datasets.DATASET
    with tempfile.TemporaryDirectory() as d:
        tdv.datasets.DATASET = Path(d)
        try:
            tdv.datasets.get_dataset("BSD68")
        except FileNotFoundError as e:
            assert "datasets/bsd68.py" in str(e)
        else:
            raise AssertionError("it did not say that BSD68 is missing")
        finally:
            tdv.datasets.DATASET = before


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
