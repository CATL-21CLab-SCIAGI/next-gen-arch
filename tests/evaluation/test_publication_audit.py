import subprocess

import pytest

from archlab.evaluation.publication_audit import audit_tree, inspect_blob


def test_publication_boundary_rejects_staging_docs_configs_and_credentials():
    assert "workspace_artifact" in inspect_blob("results/run/state.json", "100644", b"{}")
    assert "workspace_artifact" in inspect_blob("docs/guide.md", "100644", b"# hi")
    assert "workspace_artifact" in inspect_blob("recipes/run.yaml", "100644", b"a: 1")
    assert "disallowed_doc" in inspect_blob("src/notes.md", "100644", b"# notes")
    assert "disallowed_config" in inspect_blob("src/cfg.yaml", "100644", b"a: 1")
    assert inspect_blob("README.md", "100644", b"# repo\n") == []
    assert inspect_blob(".github/workflows/ci.yml", "100644", b"name: CI\n") == []
    assert "data_or_secret_file" in inspect_blob("src/weights.pt", "100644", b"weights")
    assert "data_or_secret_file" in inspect_blob("src/metrics.csv", "100644", b"a,b\n1,2\n")
    assert "non_regular_file" in inspect_blob("src/link", "120000", b"../../private")
    token = b"ghp_" + b"A" * 36
    assert inspect_blob("src/config.py", "100644", token) == ["github_token"]
    assert "internal_path" in inspect_blob("src/config.py", "100644", (b"/" + b"mnt/" + b"oss/x"))
    assert "infra_identifier" in inspect_blob("src/config.py", "100644", (b"dlc-" + b"fcq-a"))
    assert "hardware_spec" in inspect_blob("src/config.py", "100644", (b"B" + b"300"))
    assert inspect_blob("src/code.py", "100644", b"import os\ntoken = os.environ['TOKEN']\n") == []


def test_tree_audit_reads_committed_content_not_ignored_or_modified_working_files(tmp_path):
    def git(*args):
        subprocess.run(["git", "-C", str(tmp_path), *args], check=True, capture_output=True)

    git("init", "-q")
    git("config", "user.name", "Fixture")
    git("config", "user.email", "fixture@example.invalid")
    (tmp_path / "README.md").write_text("public\n")
    git("add", "README.md")
    git("commit", "-qm", "fixture")
    (tmp_path / "README.md").write_text("ghp_" + "A" * 36)
    (tmp_path / "private.pt").write_bytes(b"not published")
    result = audit_tree(tmp_path)
    assert result["passed"]
    assert result["files"] == 1
    assert result["manifest"][0]["bytes"] == len(b"public\n")
    git("add", "README.md")
    git("commit", "-qm", "unsafe fixture")
    assert not audit_tree(tmp_path)["passed"]


def _submodule_tree(tmp_path, configuration, path="third_party/verl"):
    def git(*args):
        return subprocess.run(["git", "-C", str(tmp_path), *args], check=True,
                              capture_output=True).stdout.decode().strip()

    git("init", "-q")
    git("config", "user.name", "Fixture")
    git("config", "user.email", "fixture@example.invalid")
    (tmp_path / "README.md").write_text("public\n")
    git("add", "README.md")
    git("commit", "-qm", "fixture")
    pin = git("rev-parse", "HEAD")
    if configuration is not None:
        (tmp_path / ".gitmodules").write_text(configuration)
        git("add", ".gitmodules")
    if path is not None:
        git("update-index", "--add", "--cacheinfo", f"160000,{pin},{path}")
    git("commit", "-qm", "submodule fixture")
    return pin


def test_registered_submodule_records_pin_without_reading_upstream_source(tmp_path):
    config = '[submodule "verl"]\n\tpath = third_party/verl\n\turl = https://github.com/XiaomiMiMo/verl.git\n'
    pin = _submodule_tree(tmp_path, config)
    (tmp_path / "third_party/verl").mkdir(parents=True)
    (tmp_path / "third_party/verl/weights.pt").write_bytes(b"not a published project blob")
    (tmp_path / ".gitmodules").write_text("modified working copy\n")
    result = audit_tree(tmp_path)
    assert result["passed"]
    assert result["files"] == 2
    assert result["submodules"] == [{
        "name": "verl", "path": "third_party/verl", "url": "https://github.com/XiaomiMiMo/verl.git",
        "revision": pin,
    }]


@pytest.mark.parametrize(("configuration", "path"), [
    (None, "third_party/verl"),
    ('[submodule "verl"]\npath = third_party/verl\nurl = https://example.invalid/verl.git\n', "third_party/verl"),
    ('[submodule "verl"]\npath = third_party/verl\nurl = ../verl.git\n', "third_party/verl"),
    ('[submodule "other"]\npath = other\nurl = https://github.com/XiaomiMiMo/verl.git\n', "other"),
    ('[submodule "verl"]\npath = third_party/verl\nurl = https://github.com/XiaomiMiMo/verl.git\n'
     'update = !unsafe\n', "third_party/verl"),
    ('[submodule "verl"]\npath = third_party/verl\nurl = https://github.com/XiaomiMiMo/verl.git\n'
     'url = https://example.invalid/other.git\n', "third_party/verl"),
    ('[submodule "verl"]\npath = third_party/verl\nurl = https://github.com/XiaomiMiMo/verl.git\n', None),
    ('[submodule "verl"]\npath = verl\nurl = https://github.com/XiaomiMiMo/verl.git\n', "verl"),
    ("invalid configuration\n", "third_party/verl"),
])
def test_tree_audit_rejects_unregistered_or_misconfigured_submodules(tmp_path, configuration, path):
    _submodule_tree(tmp_path, configuration, path)
    result = audit_tree(tmp_path)
    assert not result["passed"]
    assert any(row["reasons"] for row in result["findings"])
