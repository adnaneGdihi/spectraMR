"""Paths and names leave; URLs, units, keys and relative paths stay."""

import pytest

from spectramr.application.bundle_scrub import scrub


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("/project/lab/alice/data/m4raw", "m4raw"),
        ("~/runs/best.safetensors", "best.safetensors"),
        ("~alice/store/", "store"),
        ("/home/Alice Smith/store/x.h5", "x.h5"),
        ("/runs/lr=0.1/best.pt", "best.pt"),
        (
            "train --config=/home/alice/a.yaml -I/opt/inc -o /scratch/alice/out",
            "train --config=a.yaml -Iinc -o out",
        ),
        ("PATH=/usr/bin:/home/alice/bin", "PATH=bin:bin"),
        ("loaded ['/data/a/b.h5'] (see /data/c)", "loaded ['b.h5'] (see c)"),
        ("file:///home/alice/a.json", "a.json"),
    ],
)
def test_an_absolute_path_is_reduced_to_its_last_component(text, expected):
    assert scrub(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "https://doi.org/10.1000/xyz",
        "s3://bucket/key",
        "ml/100g/min",
        "µm/s",
        "data/m4raw/train",
        "./runs/a",
        "../a/b",
        "${DATA}/m4raw",
        "PSNR / SSIM at ~5 min",
        "losses/l1",
    ],
)
def test_urls_units_keys_and_relative_paths_are_left_alone(text):
    assert scrub(text) == text


def test_the_walk_covers_keys_and_containers_and_drops_host_and_user():
    record = {
        "hostname": "node01",
        "user": "alice",
        "env": [{"host": "node01", "/a/b": ("/c/d", 3, None)}],
    }
    assert scrub(record) == {"env": [{"b": ("d", 3, None)}]}
