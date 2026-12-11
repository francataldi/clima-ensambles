import hashlib
import re
import subprocess
from pathlib import Path

from clima.viewer import social_head

ROOT = Path(__file__).resolve().parents[1]
TEXTO = {".py", ".md", ".yaml", ".yml", ".toml", ".bat", ".txt", ".html", ".json", ".cfg"}
PIEZAS_DE_LA_PC = {"8c6e8e8b9a0eb983", "e4d8e2c97976e3e0", "7f93529cc8438b0c", "e3be6803d0ccd399", "60eb33388f4e0888"}


def archivos_del_repo() -> list[Path]:
    listado = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"], cwd=ROOT, capture_output=True, text=True).stdout.splitlines()
    rutas = [ROOT / nombre for nombre in listado if nombre]
    if not rutas:
        rutas = [p for p in ROOT.rglob("*") if p.is_file() and not {".git", "data", "runs"} & set(p.relative_to(ROOT).parts)]
    return [p for p in rutas if p.exists()]


def huellas(texto: str) -> set[str]:
    return {hashlib.sha256(palabra.encode()).hexdigest()[:16] for palabra in re.findall(r"[a-z]+|[0-9]+", texto.lower())}


def test_batch_files_are_ascii_crlf_and_point_to_real_files():
    bats = sorted(ROOT.glob("*.bat")) + sorted((ROOT / "scripts").glob("*.bat"))
    assert {b.name for b in bats} >= {"entrenar_todo.bat", "medir_todo.bat", "mantener_despierta.bat", "buscar_python.bat"}
    for bat in bats:
        raw = bat.read_bytes()
        raw.decode("ascii")
        assert b"\r\n" in raw and b"\n" not in raw.replace(b"\r\n", b""), bat.name
        text = raw.decode("ascii")
        assert text.startswith("@echo off")
        for ref in re.findall(r"(?:scripts|configs)\\[\w.]+", text):
            assert (ROOT / ref.replace("\\", "/")).exists(), f"{bat.name}: {ref}"
    for bat in ROOT.glob("*.bat"):
        if bat.name == "mantener_despierta.bat":
            continue
        name = bat.name
        text = bat.read_text(encoding="ascii")
        assert 'cd /d "%~dp0"' in text and "buscar_python.bat" in text and "-m pytest" in text
        assert text.count("(") == text.count(")")
        for line in text.splitlines():
            if '"%PY%"' in line and not line.rstrip().endswith("(") and "pytest" not in line:
                assert "|| (pause & exit /b 1)" in line, f"{name}: {line}"
        titles = re.findall(r"^title (\d+)/(\d+) ", text, flags=re.M)
        assert [int(a) for a, _ in titles] == list(range(1, len(titles) + 1))
        assert {int(b) for _, b in titles} == {len(titles)}


def test_documents_point_to_real_files():
    for doc in ("README.md", "README.en.md", "TECNICO.md"):
        text = (ROOT / doc).read_text(encoding="utf-8")
        for ref in set(re.findall(r"(?:scripts|configs|docs/img)/[\w./-]+\.(?:py|yaml|png|jpg|gif)", text)):
            assert (ROOT / ref).exists(), f"{doc}: {ref}"
        for ref in set(re.findall(r"`(\w+\.bat)`", text)):
            assert (ROOT / ref).exists(), f"{doc}: {ref}"
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "TECNICO.md" in readme and "workflows/tests.yml" in readme and "README.en.md" in readme
    assert "README.md" in (ROOT / "README.en.md").read_text(encoding="utf-8")
    assert (ROOT / ".github" / "workflows" / "tests.yml").exists()


def test_social_head_only_when_there_is_something_to_share():
    assert social_head({"title": "Visor"}) == ""
    head = social_head({"title": 'El "clima"', "description": "Un visor", "page_url": "https://ejemplo.org/", "image_url": "https://ejemplo.org/img.jpg"})
    assert '<meta name="description" content="Un visor">' in head
    assert '<meta property="og:title" content="El &quot;clima&quot;">' in head
    assert '<meta property="og:image" content="https://ejemplo.org/img.jpg">' in head
    assert '<meta name="twitter:card" content="summary_large_image">' in head
    assert head.count("\n") == 8


def test_ningun_archivo_nombra_las_piezas_de_la_pc():
    archivos = archivos_del_repo()
    assert len(archivos) > 20
    for path in archivos:
        rel = path.relative_to(ROOT).as_posix()
        assert not huellas(rel) & PIEZAS_DE_LA_PC, rel
        if path.suffix in TEXTO:
            assert not huellas(path.read_text(encoding="utf-8", errors="ignore")) & PIEZAS_DE_LA_PC, rel


def test_las_huellas_separan_letras_de_numeros_y_no_distinguen_mayusculas():
    principal = hashlib.sha256(b"principal").hexdigest()[:16]
    dos = hashlib.sha256(b"2").hexdigest()[:16]
    assert {principal, dos} <= huellas("configs/PRINCIPAL2.yaml")
    assert not huellas("configs/principal.yaml") & PIEZAS_DE_LA_PC
