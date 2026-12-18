import pytest

from blitzmodel.frontier import check, endpoint


def test_allowlisted_sources():
    assert endpoint("github:example/repo").endswith("/example/repo/commits/HEAD")
    assert endpoint("arxiv:2612.13258").endswith("abs/2612.13258")
    for key in ("github:a/../b", "hf:../../x", "https://example.org", "arxiv:foo"):
        with pytest.raises(ValueError):
            endpoint(key)


def test_change_detection_and_partial_failure():
    def lookup(key):
        if key == "bad":
            raise OSError("offline")
        return key
    rows = check(["same", "new", "changed", "bad"],
                 {"same": {"revision": "same"}, "changed": {"revision": "older"}}, lookup)
    assert [item["status"] for item in rows.values()] == ["same", "new", "changed", "unavailable"]
