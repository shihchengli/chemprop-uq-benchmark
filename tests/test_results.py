"""Tests of the results store: bundles of predictions and models, checked file by file against the manifests."""

import hashlib
import json
import shutil

import pandas as pd
import pytest
import yaml

from uqbench import results, store, train

KEYS = pd.DataFrame({"id": ["a", "b"], "subset": [0, 1], "target": ["y", "y"], "y": [1.5, 2.0]})
MVE = pd.DataFrame({"mve_mean": [1.25, 2.5], "mve_var": [0.1, 0.2]})


def sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def source(tmp_path):
    """A repository with the predictions and the model of one repeat, listed in its manifests."""
    root = tmp_path / "source"
    (root / "config").mkdir(parents=True)
    (root / "config" / "splits.yaml").write_text(yaml.safe_dump({"schemes": ["cluster"]}))
    store.write_keys(root, "cluster", "example", 0, KEYS, {"held_back_sha256": hashlib.sha256(b"id\na\nb\n").hexdigest()})
    store.write_model(root, "cluster", "example", 0, "mve", MVE, {"model_sha256": "m"})
    store.write_manifest(root, "cluster", [("example", 0, "mve")])
    run = root / "runs" / "cluster" / "example" / "repeat_0"
    (run / "mve" / "model_0").mkdir(parents=True)
    (run / "mve" / "model_0" / "best.pt").write_bytes(b"weights")
    (run / "fold.csv").write_text("id,smiles\n")
    (run / "held_back.csv").write_text("id\na\nb\n")
    row = {"dataset": "example", "repeat": 0, "model": "mve", "fold_sha256": sha256(run / "fold.csv"), "model_sha256": sha256(run / "mve" / "model_0" / "best.pt")}
    (run / "mve" / "job.json").write_text(json.dumps(row))
    pd.DataFrame([row]).to_csv(root / train.manifest_path("cluster"), index=False)
    return root


def clone(source, tmp_path, name="clone"):
    """What a clone of the repository has: the configuration and the manifests, no results."""
    root = tmp_path / name
    shutil.copytree(source / "config", root / "config")
    shutil.copytree(source / "data", root / "data")
    return root


def test_a_bundle_is_packed_pulled_and_verified(source, tmp_path):
    bundles = tmp_path / "bundles"
    assert results.verify(source) and results.verify(source, models=True)
    assert [path.name for path in results.pack(source, bundles)] == ["predictions-cluster.tar.gz"]
    root = clone(source, tmp_path)
    assert not results.verify(root)  # nothing is here yet
    assert results.pull(root, str(bundles)) and results.verify(root)
    assert store.load_predictions(root, "cluster", "example", 0)["mve_var"].tolist() == [0.1, 0.2]
    assert not (root / "runs").exists() and not results.verify(root, models=True)

    assert [path.name for path in results.pack(source, bundles, models=True)] == ["predictions-cluster.tar.gz", "models-cluster.tar.gz"]
    assert results.pull(root, str(bundles), models=True) and results.verify(root, models=True)
    assert (root / "runs" / "cluster" / "example" / "repeat_0" / "mve" / "model_0" / "best.pt").read_bytes() == b"weights"
    assert results.pull(root, str(bundles), models=True)  # again: nothing to do, nothing wrong


def test_a_file_that_differs_from_the_manifest_is_not_installed(source, tmp_path, capsys):
    bundles = tmp_path / "bundles"
    results.pack(source, bundles)
    root = clone(source, tmp_path)
    manifest = root / store.manifest_path("cluster")
    listed = pd.read_csv(manifest)
    listed.loc[listed["model"] == "mve", "sha256"] = "0" * 64  # the clone expects another file
    listed.to_csv(manifest, index=False)
    assert not results.pull(root, str(bundles))
    assert "differs from the manifest" in capsys.readouterr().out
    assert not (root / store.model_file("cluster", "example", 0, "mve")).exists()
    assert (root / store.model_file("cluster", "example", 0, "keys")).exists()  # the good file is installed


def test_a_file_that_is_here_is_never_replaced(source, tmp_path, capsys):
    bundles = tmp_path / "bundles"
    results.pack(source, bundles)
    root = clone(source, tmp_path)
    mine = root / store.model_file("cluster", "example", 0, "mve")
    mine.parent.mkdir(parents=True)
    mine.write_text("mve_mean,mve_var\n9,9\n9,9\n")
    assert not results.pull(root, str(bundles))
    assert "is here with another content" in capsys.readouterr().out
    assert mine.read_text() == "mve_mean,mve_var\n9,9\n9,9\n"


def test_nothing_is_packed_from_files_that_differ_from_the_manifest(source, tmp_path):
    (source / store.model_file("cluster", "example", 0, "mve")).write_text("mve_mean,mve_var\n9,9\n9,9\n")
    with pytest.raises(results.ResultsError, match="differ"):
        results.pack(source, tmp_path / "bundles")
    assert not (tmp_path / "bundles").exists()


def test_pulling_needs_a_location(source, tmp_path):
    root = clone(source, tmp_path)
    with pytest.raises(results.ResultsError, match="location"):
        results.pull(root)
    (root / "config" / "results.yaml").write_text(yaml.safe_dump({"location": str(tmp_path / "bundles")}))
    results.pack(source, tmp_path / "bundles")
    assert results.pull(root)


def test_the_commands_of_the_results_store(source, tmp_path, capsys):
    from uqbench.cli import main

    bundles = tmp_path / "bundles"
    main(["--root", str(source), "results", "pack", str(bundles)])
    root = clone(source, tmp_path)
    with pytest.raises(SystemExit) as stop:
        main(["--root", str(root), "results", "verify"])
    assert stop.value.code == 1 and "0 here and as listed" in capsys.readouterr().out
    main(["--root", str(root), "results", "pull", str(bundles)])
    main(["--root", str(root), "results", "verify"])
    with pytest.raises(SystemExit) as stop:
        main(["--root", str(root), "results", "pull", str(tmp_path / "nowhere")])
    assert stop.value.code == 1
    with pytest.raises(SystemExit) as stop:  # no location: a message, not a traceback
        main(["--root", str(root), "results", "pull"])
    assert stop.value.code == 1 and "location" in capsys.readouterr().out


def test_bundles_are_pulled_from_a_web_address(source, tmp_path):
    import functools
    import http.server
    import threading

    bundles = tmp_path / "bundles"
    results.pack(source, bundles)
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(bundles))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        root = clone(source, tmp_path)
        address = f"http://127.0.0.1:{server.server_address[1]}"
        assert results.pull(root, address + "/") and results.verify(root)
        assert not results.pull(clone(source, tmp_path, "other"), address + "/nowhere")
    finally:
        server.shutdown()


def test_bundles_do_not_depend_on_who_packs_them_or_when(source, tmp_path):
    import tarfile

    (first,) = results.pack(source, tmp_path / "first")
    for file in (source / "predictions").rglob("*.csv"):
        file.touch()
    (second,) = results.pack(source, tmp_path / "second")
    assert first.read_bytes() == second.read_bytes()
    with tarfile.open(first) as bundle:
        for member in bundle:
            assert (member.uname, member.gname, member.uid, member.gid, member.mtime) == ("", "", 0, 0, 0)


def test_the_controlled_scheme_is_in_the_bundles_only_when_it_has_predictions(source, tmp_path):
    schemes = results.schemes_of(source)
    assert "controlled" not in schemes
    assert [path.name for path in results.pack(source, tmp_path / "before")] == [f"predictions-{scheme}.tar.gz" for scheme in schemes]

    manifest = source / store.manifest_path("controlled")
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(",".join(store.MANIFEST_COLUMNS) + "\n")  # a manifest without a line
    assert results.schemes_of(source) == schemes

    pd.DataFrame([{"dataset": "s", "repeat": 0, "model": "mve", "rows": 1, "sha256": "0" * 64}]).to_csv(manifest, index=False)
    assert results.schemes_of(source) == [*schemes, "controlled"]
