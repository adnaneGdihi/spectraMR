"""A run page lists the run's files in place, relative to the hub root."""

from __future__ import annotations

from pathlib import Path

from spectramr.infrastructure.reporting.hub.run_assets import run_assets


def test_run_assets_lists_figures_images_and_links(campaigns: Path, tmp_path: Path) -> None:
    hub = tmp_path / "hub"
    hub.mkdir()
    run = campaigns / "camp_a" / "arm_r4"
    a = run_assets(run, hub)
    [fig] = a["figures"]
    assert fig["id"] == "fig_1_2_learning_curves"
    assert fig["caption"] and fig["family"]
    assert (hub / fig["png"]).resolve() == (run / "report/figures/fig_1_2_learning_curves.png")
    assert fig["pdf"] is not None
    [step] = a["val_images"]
    assert step["step"] == 100 and len(step["real"]) == len(step["fake"]) == 1
    assert {"config"} <= a["links"].keys()
    assert a["snapshots"] == []


def test_run_assets_never_writes_into_the_run(campaigns: Path, tmp_path: Path) -> None:
    run = campaigns / "camp_a" / "arm_r4"
    before = sorted(p for p in run.rglob("*"))
    run_assets(run, tmp_path)
    assert sorted(p for p in run.rglob("*")) == before


def test_gradient_norms_pivot_keeps_the_resumed_value(tmp_path: Path) -> None:
    from spectramr.infrastructure.reporting.hub.run_assets import gradient_norms

    d = tmp_path / "analysis" / "gradient_logs"
    d.mkdir(parents=True)
    (d / "gradient_norms.csv").write_text(
        "iteration,layer,grad_share,update_ratio,weight_norm,world_size\n"
        "100,a,0.6,0.001,1,1\n100,b,0.8,0.002,1,1\n"
        "200,a,0.5,0.003,1,1\n200,b,0.9,0.004,1,1\n"
        "200,a,0.5,0.009,1,1\n"  # the resumed run repeats step 200
    )
    g = gradient_norms(tmp_path)
    assert g["layers"] == ["a", "b"] and g["iterations"] == [100, 200]
    assert g["update_ratio"] == [[0.001, 0.009], [0.002, 0.004]]
    assert gradient_norms(tmp_path / "none") is None


def test_gradient_conflict_matrix_and_worst_pairs(tmp_path: Path) -> None:
    from spectramr.infrastructure.reporting.hub.run_assets import gradient_conflict

    d = tmp_path / "analysis" / "gradient_logs"
    d.mkdir(parents=True)
    head = "iteration,step_name,term_i,term_j,cos,norm_i,norm_j,ratio,n_params,scope,world_size\n"
    (d / "gradient_conflict.csv").write_text(
        head + "0,g,a,b,0.5,1,1,1,9,all,1\n0,g,a,c,-0.2,1,1,1,9,all,1\n0,g,b,c,,1,0,,9,all,1\n"
        "10,g,a,b,0.4,1,1,1,9,all,1\n10,g,a,c,-0.9,1,1,1,9,all,1\n10,g,b,c,0.1,1,1,1,9,all,1\n"
        "10,g,a,c,-0.8,1,1,1,9,all,1\n"  # the resumed run repeats step 10
    )
    c = gradient_conflict(tmp_path, top=2)["g"]
    assert c["iteration"] == 10 and c["terms"] == ["a", "b", "c"]
    assert c["matrix"] == [[1.0, 0.4, -0.8], [0.4, 1.0, 0.1], [-0.8, 0.1, 1.0]]
    assert [ln["pair"] for ln in c["lines"]] == ["a / c", "b / c"]
    assert c["lines"][0]["cos"] == [-0.2, -0.8]
    assert c["world_size"] == 1
    assert gradient_conflict(tmp_path / "none") is None


def test_gradient_conflict_keeps_the_world_size_of_rank_local_rows(tmp_path: Path) -> None:
    from spectramr.infrastructure.reporting.hub.run_assets import gradient_conflict

    d = tmp_path / "analysis" / "gradient_logs"
    d.mkdir(parents=True)
    (d / "gradient_conflict.csv").write_text(
        "iteration,step_name,term_i,term_j,cos,norm_i,norm_j,ratio,n_params,scope,world_size,"
        "reduction\n0,g,a,b,0.5,1,1,1,9,all,4,rank_local\n"
    )
    assert gradient_conflict(tmp_path)["g"]["world_size"] == 4


def test_line_saliency_groups_rows_by_probed_slice(tmp_path: Path) -> None:
    from spectramr.infrastructure.reporting.hub.run_assets import line_saliency

    assert line_saliency(tmp_path) is None
    d = tmp_path / "inference_test" / "test"
    d.mkdir(parents=True)
    (d / "kspace_line_saliency.csv").write_text(
        "case_id,slice,line,acquired,mode,saliency\n"
        "s1/3,0,1,0,add,0.2\ns1/3,0,0,1,drop,0.5\ns2/4,1,0,1,drop,\n"
    )
    s = line_saliency(tmp_path)
    assert s["source"] == "inference_test/test/kspace_line_saliency.csv"
    first, second = s["slices"]
    assert (first["case"], first["line"], first["acquired"]) == ("s1/3", [0, 1], [1, 0])
    assert first["saliency"] == [0.5, 0.2]
    assert second["saliency"] == [None]
    (tmp_path / "test").mkdir()
    (tmp_path / "test" / "kspace_line_saliency.csv").write_text("case_id,slice\n")
    assert line_saliency(tmp_path) is None  # the run's own test pass wins, and it is empty
