"""Synthetic cross-checkout regressions for the source-only release check."""

import json

import pytest

from scripts.check_self_contained import check


IDENTITY = "YuhuaJiang2002/HarnessMM"


def build_source(tmp_path, identity=IDENTITY):
    root = tmp_path / "source"
    root.mkdir()
    (root / "pyproject.toml").write_text(
        '[project.urls]\nRepository = "https://github.com/' + identity + '"\n'
    )
    (root / "SOURCE_MANIFEST.json").write_text(json.dumps({"files": []}))
    return root


@pytest.fixture
def source(tmp_path):
    return build_source(tmp_path)


def test_official_microsoft_mirror_link_is_attribution(source):
    (source / "README.md").write_text(
        "HarnessMinusMinus is also hosted by Microsoft at "
        "[microsoft/HarnessMinusMinus](https://github.com/microsoft/HarnessMinusMinus), "
        "where you can find the project code and documentation.\n"
    )
    assert check(source)[0] == []


def test_repository_identity_link_is_allowed(source):
    (source / "README.md").write_text("https://github.com/" + IDENTITY)
    assert check(source)[0] == []


@pytest.mark.parametrize("repository", [
    "YuhuaJiang2002/HarnessMM-R",
    "YuhuaJiang2002/HarnessMinusMinus",
    "YuhuaJiang2002/PhiAgent-0",
    "jlon/pi-harnessmm",
    "DSH-Extensions-list/dsh-harnessmm",
])
def test_sibling_checkout_links_remain_rejected(source, repository):
    (source / "README.md").write_text("https://github.com/" + repository)
    errors, _ = check(source)
    assert errors
    assert errors[0].startswith("README.md: points to another project:")


def test_mirror_exception_is_scoped_to_the_authors_official_home(tmp_path):
    root = build_source(tmp_path, identity="microsoft/HarnessMinusMinus")
    (root / "README.md").write_text("https://github.com/" + IDENTITY)
    errors, _ = check(root)
    assert errors
    assert errors[0].startswith("README.md: points to another project:")
