"""Serializable WU experiment knobs shared by the server and learner."""

import json

DEFAULTS = {
    "actor_width": 128,
    "critic_width": 128,
    "predictor_width": 128,
    "reader_width": 32,
    "actor_layers": 4,
    "critic_layers": 4,
    "predictor_layers": 2,
    "draw_gate_layer": 1,
    "draw_width": 24,
}


def options(parser):
    parser.add_argument(
        "--gpus",
        type=int,
        choices=range(1, 9),
        help="visible CUDA devices to use, in order",
    )
    parser.add_argument(
        "--profile", choices=["small", "large"], help="legacy 388 updates or scaled WU"
    )
    parser.add_argument(
        "--tables-per-gpu",
        type=int,
        choices=[256, 512, 1024],
        help="normal tables, half as many drill tables",
    )
    parser.add_argument(
        "--drill-multiplier",
        type=int,
        choices=[1, 10],
        help="multiply only the large profile's 912,000 practice hands",
    )
    parser.add_argument(
        "--jax-tables",
        choices=["gpu", "cpu"],
        help="optional MahJax tables for normal games",
    )
    for name, value in DEFAULTS.items():
        parser.add_argument(
            "--" + name.replace("_", "-"), type=int, help=f"default {value}"
        )
    parser.add_argument(
        "--critic-draw-gate-layer", type=int, help="defaults to --draw-gate-layer"
    )


def architecture(data):
    values = DEFAULTS | data
    values.setdefault("critic_draw_gate_layer", values["draw_gate_layer"])
    if set(values) != set(DEFAULTS) | {"critic_draw_gate_layer"} or any(
        type(v) is not int or v < 1 for v in values.values()
    ):
        raise ValueError("invalid WU architecture")
    for name in ("actor_width", "critic_width", "predictor_width", "reader_width"):
        if values[name] % 4:
            raise ValueError(f"{name} must divide evenly across four attention heads")
    for tower, gate in (
        ("actor", "draw_gate_layer"),
        ("critic", "critic_draw_gate_layer"),
    ):
        if values[gate] >= values[tower + "_layers"]:
            raise ValueError(f"{tower} needs at least one layer after its draw gate")
    return values


def settings(args, count, saved=None):
    """Persist logical batches across restarts even when fewer workers return."""
    saved = saved or {}
    arch = architecture(saved.get("arch", {}))
    for key in arch:
        if (value := getattr(args, key)) is not None:
            arch[key] = value
    if not saved and args.critic_draw_gate_layer is None:
        arch["critic_draw_gate_layer"] = arch["draw_gate_layer"]
    profile = args.profile or saved.get(
        "profile", "small" if saved or args.device == "cpu" else "large"
    )
    large = profile == "large"
    shards = saved.get("shards", count if large else 2)
    if count > shards:
        raise ValueError(
            "more workers than saved shards. Lower --gpus or choose a new --out"
        )
    if not large and (args.tables_per_gpu or args.drill_multiplier):
        raise ValueError("table and practice scaling require --profile large")
    default = min(1024, 2048 // shards)
    default = max(x for x in (256, 512, 1024) if x <= default)
    config = {
        "arch": architecture(arch),
        "profile": profile,
        "shards": shards,
        "tables_per_gpu": (args.tables_per_gpu or saved.get("tables_per_gpu", default))
        if large
        else None,
        "drill_multiplier": (args.drill_multiplier or saved.get("drill_multiplier", 1))
        if large
        else None,
        "jax_tables": args.jax_tables or saved.get("jax_tables"),
    }
    if saved and any(saved.get(k, v) != v for k, v in config.items()):
        raise ValueError(
            "WU settings changed. Choose a new --out or resume without overrides"
        )
    return config


def flags(config):
    result = []
    if config["profile"] == "large":
        result += [
            "--wu-tables",
            str(config["tables_per_gpu"] * config["shards"]),
            "--wu-drills",
            str(config["drill_multiplier"]),
        ]
    if config.get("wu_lr"):
        result += ["--wu-lr", config["wu_lr"]]
    if config["arch"] != architecture({}):
        result += ["--wu-arch", json.dumps(config["arch"], sort_keys=True)]
    if config["jax_tables"]:
        result += ["--jax-tables", config["jax_tables"]]
    return result
