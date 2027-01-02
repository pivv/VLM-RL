"""Serializable WU experiment knobs shared by the server and learner."""

import argparse
import json

from experiments import mahjong_wu_scale as scale
from experiments.mahjong_wu_scale import MICRO_BATCH, PRISM_BATCH, repack

LEGACY_REPLAY = 32_768
DEFAULT_REPLAY = 0
LIMITS = {
    "normal_tables_per_gpu": (0, 128, 256, 384, 512, 768, 896, 1024),
    "practice_tables_per_gpu": (0, 128, 256, 384, 512, 768, 1024, 1536, 1920, 2048),
    "practice_prism_batch": (256, 512, 1024, 2048, 4096),
    "prism_batch": (256, 512, 1024, 2048, 4096),
}


def collection_options(parser):
    for name, choices in LIMITS.items():
        parser.add_argument(
            "--" + name.replace("_", "-"),
            type=int,
            choices=choices,
            help={
                "normal_tables_per_gpu": "concurrent full matches per collector, refill at match end (0 = all)",
                "practice_tables_per_gpu": "active hands per practice collector, refill at settlement (0 = all)",
                "practice_prism_batch": "concurrent PRISM arms per practice collector",
                "prism_batch": "concurrent PRISM arms per normal collector",
            }[name],
        )


MICRO_BATCHES = (128, 256, 512, *range(1024, 8193, 1024))

# Defaults for checkpoints that predate the explicit Actor inputs.
UPGRADES = (
    "opponent_style",
    "meld_visibility",
    "action_outcomes",
    "oracle_draws",
    "matchup_forecast",
    "rival_settlement",
    "pair_input_mlp",
    "rival_shape",
    "all_seat_ranks",
    "joint_ranks",
    "outside_profiles",
    "concealed_profiles",
    "dora_profiles",
    "detailed_routes",
)
LEGACY_EVIDENCE = {
    "public_interaction": False,
    "actor_placement": False,
    "all_seat_ranks": False,
    "joint_ranks": False,
    "public_latent": False,
    "public_hybrid": False,
    "reader_passage": False,
    "reader_discard_sources": False,
    "reader_all_rivers": False,
    "hand_ron": False,
    "reader_counts_only": False,
    "canonical_suits": False,
    "opponent_style": False,
    "action_outcomes": False,
    "oracle_draws": False,
    "matchup_forecast": False,
    "rival_settlement": False,
    "rival_shape": False,
    "pair_hands": False,
    "pair_input_mlp": False,
    "pair_melds": False,
    "placement_outcomes": False,
    "early_faces": False,
    "meld_visibility": False,
    "actor_seat_latent": True,
    "river_risk": False,
    "meld_yaku": False,
    "flush_profiles": False,
    "outside_profiles": False,
    "concealed_profiles": False,
    "dora_profiles": False,
    "detailed_routes": False,
    "actor_later_calls": False,
    "oracle_predictor": True,
}


VRPO_EVIDENCE = {
    "public_interaction": False,
    "actor_placement": False,
    "all_seat_ranks": False,
    "joint_ranks": False,
    "public_latent": False,
    "public_hybrid": False,
    "reader_passage": False,
    "reader_discard_sources": False,
    "reader_all_rivers": False,
    "hand_ron": False,
    "reader_counts_only": False,
    "canonical_suits": False,
    "opponent_style": False,
    "action_outcomes": False,
    "oracle_draws": False,
    "matchup_forecast": False,
    "rival_settlement": False,
    "rival_shape": False,
    "pair_hands": False,
    "pair_input_mlp": False,
    "pair_melds": False,
    "placement_outcomes": False,
    "early_faces": False,
    "meld_visibility": False,
    "actor_seat_latent": False,
    "river_risk": True,
    "meld_yaku": True,
    "flush_profiles": True,
    "outside_profiles": False,
    "concealed_profiles": False,
    "dora_profiles": False,
    "detailed_routes": False,
    "actor_later_calls": True,
    "oracle_predictor": False,
}
EVENT_RATES = {"event_mask": 0.01, "event_noise": 0.05, "event_shuffle": 0.02}


def evidence_settings(args, mode, saved=None):
    saved = saved or {}
    defaults = LEGACY_EVIDENCE if saved or mode != "vrpo" else VRPO_EVIDENCE
    evidence = {}
    for key in LEGACY_EVIDENCE:
        value = getattr(args, key, None)
        prior = saved.get(key, defaults[key])
        if (
            saved
            and value is not None
            and value != prior
            and not (key in UPGRADES and value)
        ):
            raise ValueError(f"changing {key} requires a new run")
        evidence[key] = prior if value is None else value
    if evidence["actor_placement"] and getattr(args, "all_seat_ranks", None) is None:
        evidence["all_seat_ranks"] = True
    if evidence["all_seat_ranks"] and not evidence["actor_placement"]:
        raise ValueError("--all-seat-ranks requires --actor-placement")
    if evidence["all_seat_ranks"] and getattr(args, "joint_ranks", None) is None:
        evidence["joint_ranks"] = True
    if evidence["joint_ranks"] and not evidence["all_seat_ranks"]:
        raise ValueError("--joint-ranks requires --all-seat-ranks")
    for key in ("dora_profiles", "detailed_routes"):
        if getattr(args, key, None) is None and key not in saved:
            evidence[key] = evidence["public_interaction"]
    for key in ("outside_profiles", "concealed_profiles"):
        if getattr(args, key, None) is None and key not in saved:
            evidence[key] = evidence["public_interaction"] and evidence["meld_yaku"]
    if (
        not saved
        and not evidence["meld_yaku"]
        and getattr(args, "flush_profiles", None) is None
    ):
        evidence["flush_profiles"] = False
    if not evidence["oracle_predictor"] and mode != "vrpo":
        raise ValueError("disabling oracle predictor inputs requires VRPO")
    enabled = evidence["river_risk"] or evidence["meld_yaku"]
    for key, rate in EVENT_RATES.items():
        value = getattr(args, key, None)
        active = enabled and (key != "event_shuffle" or evidence["river_risk"])
        prior = saved.get(key, 0.0 if saved or not active or mode != "vrpo" else rate)
        # Placement resumes with clean Actor inputs even if the old run
        # deliberately perturbed public forecasts. Keep legacy recipes intact.
        if value is None and evidence["placement_outcomes"]:
            value = 0.0
        if saved and value is not None and value != prior and value != 0.0:
            raise ValueError(f"changing {key} requires a new run")
        evidence[key] = prior if value is None else value
    check_event_rates(evidence)
    return evidence


def event_history(saved, config, completed):
    """Old manifests used the same rates for every saved checkpoint."""
    history = list(saved.get("event_history", []))
    if saved and not history:
        history.append(dict(first=1, **{k: saved.get(k, 0.0) for k in EVENT_RATES}))
    rates = {k: config.get(k, 0.0) for k in EVENT_RATES}
    while history and history[-1]["first"] > completed:
        history.pop()
    if not history or any(history[-1][k] != v for k, v in rates.items()):
        history.append(dict(first=completed + 1, **rates))
    return history


def rates_at(config, step):
    history = config.get("event_history", [])
    source = next((row for row in reversed(history) if row["first"] <= step), config)
    return tuple(float(source.get(k, 0)) for k in EVENT_RATES)


def check_event_rates(config):
    if config.get("concealed_profiles") and not config["meld_yaku"]:
        raise ValueError("concealed profiles require meld yaku")
    if config.get("outside_profiles") and not config["meld_yaku"]:
        raise ValueError("outside profiles require meld yaku")
    if config.get("flush_profiles") and not config["meld_yaku"]:
        raise ValueError("flush profiles require meld yaku")
    mask, noise, shuffle = (config[k] for k in EVENT_RATES)
    if not (min(mask, noise, shuffle) >= 0 and mask + noise + shuffle <= 1):
        raise ValueError("event rates must be probabilities with sum <= 1")
    if config.get("public_latent") and (mask or noise or shuffle):
        raise ValueError("explicit forecast perturbations require probability inputs")
    if shuffle and not config["river_risk"]:
        raise ValueError("event shuffle requires river risk")
    if (mask or noise) and not (config["river_risk"] or config["meld_yaku"]):
        raise ValueError("event perturbation needs river risk or meld yaku")


def evidence_options(parser):
    parser.add_argument(
        "--event-shuffle",
        type=float,
        help="swap plausible pairs of nearby wait estimates",
    )
    parser.add_argument(
        "--event-mask",
        type=float,
        help="mask one rival prediction group during normal play",
    )
    parser.add_argument(
        "--event-noise",
        type=float,
        help="perturb one rival prediction group during normal play",
    )
    for key, help_text in (
        (
            "public_interaction",
            "replace private matchup hands with one four-seat public Transformer",
        ),
        (
            "reader_passage",
            "add per-seat public safety, tsumogiri and claim evidence to 34 face queries",
        ),
        (
            "reader_discard_sources",
            "mark upstream and other public discards and unclaimed copies per seat",
        ),
        (
            "reader_all_rivers",
            "allow all public discards as keys in the final joint reader layer",
        ),
        (
            "reader_counts_only",
            "use remaining counts and 34 face keys without private hand tokens",
        ),
        (
            "hand_ron",
            "refine ron logits with contextual hand and matching opponent face tokens",
        ),
        (
            "opponent_style",
            "predict rival responses and conditional rank reversals after discards, calls and riichi",
        ),
        (
            "early_faces",
            "read public 34-face tokens alongside discards and melds from layer one",
        ),
        (
            "matchup_forecast",
            "add calculated discard prospects to private matchup hands",
        ),
        (
            "rival_settlement",
            "add rival-specific tsumo payments, gap changes and direct-hit requirements",
        ),
        (
            "rival_shape",
            "classify current opponent shanten and remaining effective or waiting copies",
        ),
        ("pair_melds", "include our fixed meld tiles in each private matchup hand"),
        (
            "placement_outcomes",
            "forecast hand-end and final rank for each action",
        ),
        (
            "actor_placement",
            "read rank predictions from final Actor tokens in public WU",
        ),
        ("all_seat_ranks", "predict hand-end and final ranks for all four seats"),
        ("joint_ranks", "train both Actor rank forecasts on the same 24 orders as GRP"),
        (
            "public_latent",
            "use public hidden states instead of explicit Actor predictions",
        ),
        ("public_hybrid", "combine probability inputs and public hidden states"),
        ("pair_hands", "one separately masked view of our hand per rival"),
        ("pair_input_mlp", "adapt private hand and matchup tokens before attention"),
        (
            "action_outcomes",
            "learn ron, tsumo, rank and call outcomes by chosen action class",
        ),
        ("meld_visibility", "estimate our public readiness after chi and pon"),
        ("canonical_suits", "canonical suit order with physical green-tile indicators"),
        ("actor_seat_latent", "pass public seat hidden states to the Actor"),
        ("river_risk", "predict waits around opponents' discards"),
        ("meld_yaku", "predict yaku participation for each opponent meld"),
        (
            "outside_profiles",
            "predict outside hands and their three subtypes on public seats",
        ),
        (
            "detailed_routes",
            "add 11 structural yaku routes to WU hand and draw forecasts",
        ),
        (
            "dora_profiles",
            "predict concealed dora and red five ownership on public seats",
        ),
        (
            "concealed_profiles",
            "predict sanankou, iipeiko and ryanpeikou on public seats",
        ),
        (
            "flush_profiles",
            "share suit and conditional flush, dragon and wind yaku predictions across sets",
        ),
        ("actor_later_calls", "use conditional later call forecasts on hand tiles"),
        (
            "oracle_draws",
            "use calculated draw odds and wait switches in the independent Critic",
        ),
        ("oracle_predictor", "include the public predictor in the VRPO Critic"),
    ):
        parser.add_argument(
            "--" + key.replace("_", "-"),
            action=argparse.BooleanOptionalAction,
            help=help_text,
        )


DEFAULTS = {
    "actor_width": 128,
    "critic_width": 128,
    "predictor_width": 128,
    "reader_width": 32,
    "actor_layers": 6,
    "critic_layers": 6,
    "predictor_layers": 2,
    "draw_gate_layer": 2,
    "draw_width": 24,
}


def policy_options(parser):
    """Policy switches understood by both the WU launcher and the fleet."""
    evidence_options(parser)
    parser.add_argument(
        "--input-width", type=int, help="shared WU token and readout width"
    )
    parser.add_argument("--critic-mode", choices=("ppo", "vrpo"))
    parser.add_argument(
        "--reader-layers",
        type=int,
        help="WU seat-and-face attention layers after public history (default 2)",
    )
    parser.add_argument(
        "--legacy-reader",
        action="store_true",
        help="use the previous late hand correction",
    )
    parser.add_argument(
        "--reader-ffn",
        action=argparse.BooleanOptionalAction,
        help="use pre-norm Transformer blocks after the 34-face join (default on for new runs)",
    )
    parser.add_argument("--oracle-forecast", action=argparse.BooleanOptionalAction)
    parser.add_argument("--oracle-risk", action=argparse.BooleanOptionalAction)
    parser.add_argument("--prism-rollin", action=argparse.BooleanOptionalAction)
    parser.add_argument("--no-normal-prism", action="store_true", default=None)
    parser.add_argument(
        "--prism-step-share",
        type=float,
        help="normal branch steps / total steps, 0 for unbounded (default)",
    )
    parser.add_argument("--ron-distribution", action=argparse.BooleanOptionalAction)


# Only the launcher selects this preset. Old runs retain their own model and
# training targets even when resumed via the same shell shortcut.
PRIVATE_OPTIONS = (
    "opponent_style",
    "action_outcomes",
    "matchup_forecast",
    "pair_hands",
    "pair_input_mlp",
    "pair_melds",
)
FTT_WIDTH = 192
FTT_MODEL = {
    "input_width": FTT_WIDTH,
    "actor_width": FTT_WIDTH,
    "actor_layers": 6,
    "draw_gate_layer": 2,
    "critic_width": FTT_WIDTH,
    "critic_layers": 4,
    "critic_draw_gate_layer": 1,
    "predictor_width": FTT_WIDTH,
    "reader_width": FTT_WIDTH,
    "predictor_layers": 1,
    "reader_layers": 3,
    "reader_passage": True,
    "reader_discard_sources": True,
    "wu_predictor_lr_factor": 0.5,
    "wu_ron_pair_weight": 0.2,
    "wu_defense_weight": 1.5,
    "reader_counts_only": True,
    "canonical_suits": True,
    "opponent_style": True,
    "action_outcomes": True,
    "oracle_draws": True,
    "matchup_forecast": True,
    "rival_settlement": True,
    "rival_shape": True,
    "pair_hands": True,
    "pair_input_mlp": True,
    "pair_melds": True,
    "placement_outcomes": True,
    "early_faces": True,
    "meld_visibility": True,
}


def options(parser):
    policy_options(parser)
    parser.add_argument(
        "--ftt-model",
        action="store_true",
        help="new FTT model defaults on first launch only",
    )
    collection_options(parser)
    scale.schedule_options(parser)
    parser.add_argument(
        "--elastic-gpus",
        action="store_true",
        help="scale future collection sizes and PPO microbatches per GPU on resume",
    )
    parser.add_argument(
        "--practice-pack",
        type=int,
        choices=(1, 2, 4),
        help="combine up to N like practice blocks per policy collection, from the next save boundary",
    )
    parser.add_argument("--self-play-only", action="store_true", default=None)
    parser.add_argument(
        "--normal-ppo",
        choices=("mahjax", "original"),
        help="normal self-play only: one pass at 8192 or two passes at 2048",
    )
    parser.add_argument(
        "--practice-minibatch",
        type=int,
        choices=scale.PRACTICE_BATCHES,
        help="global PPO rows per practice optimizer step (default 2048, retained on resume)",
    )
    parser.add_argument(
        "--ppo-microbatch",
        type=int,
        choices=MICRO_BATCHES,
        help=f"total rows per forward/backward across all learner GPUs (default {MICRO_BATCH})",
    )
    parser.add_argument(
        "--replay-capacity",
        type=int,
        choices=(0, LEGACY_REPLAY, 524_288, 1_048_576),
        help="large WU extra CPU predictor replay (default off, 524288 for expanded replay)",
    )
    parser.add_argument(
        "--replay-half-life",
        type=int,
        choices=(0, 2, 4, 8, 16),
        help="future predictor replay half-life in normal collections (0 disables)",
    )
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


# Early WU manifests omitted the architecture when it matched the built-in
# policy. Keep this exact layout on resume, independently of new-run defaults.
ORIGINAL_ARCH = architecture(
    {"actor_layers": 4, "critic_layers": 4, "draw_gate_layer": 1}
)


def settings(args, count, saved=None, *, completed=0):
    """Persist logical batches across restarts even when fewer workers return."""
    saved = saved or {}
    if not saved and getattr(args, "ftt_model", False):
        defaults = {k: v for k, v in FTT_MODEL.items() if getattr(args, k) is None}
        if args.public_interaction:
            if args.actor_placement is None:
                defaults["actor_placement"] = True
            for key in PRIVATE_OPTIONS:
                defaults.pop(key, None)
        if args.predictor_width is not None and args.reader_width is None:
            defaults["reader_width"] = args.predictor_width
        if args.oracle_predictor or args.oracle_forecast is False:
            defaults.pop("oracle_draws", None)
            defaults.pop("rival_shape", None)
        if args.reader_passage is False:
            defaults.pop("reader_discard_sources", None)
        if args.hand_ron:
            defaults.pop("reader_counts_only", None)
        if args.hand_ron or args.reader_counts_only is False:
            defaults.pop("opponent_style", None)
            defaults.pop("early_faces", None)
        if (
            args.hand_ron
            or args.reader_counts_only is False
            or args.opponent_style is False
        ):
            defaults.pop("action_outcomes", None)
            defaults.pop("pair_hands", None)
            defaults.pop("pair_input_mlp", None)
            defaults.pop("matchup_forecast", None)
            defaults.pop("rival_settlement", None)
        if args.pair_hands is False:
            defaults.pop("pair_input_mlp", None)
        if not args.public_interaction and (
            args.matchup_forecast is False or args.pair_hands is False
        ):
            defaults.pop("rival_settlement", None)
        if not defaults.get("pair_hands", args.pair_hands):
            defaults.pop("pair_melds", None)
        if not (
            defaults.get("rival_settlement", args.rival_settlement)
            and (
                args.public_interaction
                or defaults.get("action_outcomes", args.action_outcomes)
            )
        ):
            defaults.pop("placement_outcomes", None)
        args = argparse.Namespace(**(vars(args) | defaults))
    if saved.get("jax_tables"):
        raise ValueError(
            "This run used the optional MahJax validation engine. "
            "Resume with its original revision or choose a new WU output directory."
        )
    # Before input_width was recorded, WU always used the 128-wide recipe,
    # even when every attention layer in the manifest was already 192-wide.
    previous_width = saved.get("input_width", 128)
    input_width = previous_width if args.input_width is None else args.input_width
    if input_width < 1 or input_width % 4:
        raise ValueError("--input-width must be positive and divisible by four")
    if saved and input_width != previous_width:
        raise ValueError("changing WU input width requires a new --out")
    arch = architecture(saved.get("arch", ORIGINAL_ARCH if saved else {}))
    for key in arch:
        if (value := getattr(args, key)) is not None:
            arch[key] = value
    if not saved and args.critic_draw_gate_layer is None:
        arch["critic_draw_gate_layer"] = arch["draw_gate_layer"]
    profile = args.profile or saved.get(
        "profile", "small" if saved or args.device == "cpu" else "large"
    )
    large = profile == "large"
    elastic = (
        scale.elastic_workers(saved.get("wu_packing", "")) is not None
        if saved
        else getattr(args, "elastic_gpus", False)
    )
    if elastic and not large:
        raise ValueError("--elastic-gpus requires --profile large")
    shards = count if elastic else saved.get("shards", count if large else 2)
    if count > shards:
        raise ValueError(
            "more workers than saved shards. Lower --gpus or choose a new --out"
        )
    if not large and (
        args.tables_per_gpu
        or scale.schedule_flags(vars(args))
        or getattr(args, "practice_pack", None)
        or any(getattr(args, key, None) is not None for key in LIMITS)
        or getattr(args, "ppo_microbatch", None)
        or getattr(args, "normal_ppo", None)
        or getattr(args, "practice_minibatch", None)
        or args.drill_multiplier
        or args.replay_capacity is not None
        or args.replay_half_life is not None
    ):
        raise ValueError("table and practice scaling require --profile large")
    default = 1024 if elastic else min(1024, 2048 // shards)
    default = max(x for x in (256, 512, 1024) if x <= default)
    prices = getattr(args, "ron_distribution", None)
    if prices is None:
        prices = saved.get("ron_distribution", not saved)
    if saved and prices != saved.get("ron_distribution", False):
        raise ValueError("changing the ron head requires a new run")
    mode = getattr(args, "critic_mode", None) or saved.get("critic_mode", "ppo")
    if saved and mode != saved.get("critic_mode", "ppo"):
        raise ValueError("changing critic mode requires a new run")
    evidence = evidence_settings(args, mode, saved)
    depth = getattr(args, "reader_layers", None)
    if getattr(args, "legacy_reader", False):
        if depth is not None:
            raise ValueError("use --reader-layers or --legacy-reader separately")
    elif depth is None:
        depth = saved.get("reader_layers", None if saved else 2)
    if depth is not None and depth < 1:
        raise ValueError("reader layers must be positive")
    if evidence["reader_discard_sources"] and not evidence["reader_passage"]:
        raise ValueError("--reader-discard-sources requires --reader-passage")
    if evidence["reader_passage"] and depth is None:
        raise ValueError("--reader-passage requires a joint reader")
    if saved and saved.get("reader_layers") != depth:
        raise ValueError("changing the seat-and-face reader depth requires a new run")
    ffn = getattr(args, "reader_ffn", None)
    if ffn is None:
        ffn = depth is not None and saved.get("reader_ffn", not saved)
    if ffn and depth is None:
        raise ValueError("--reader-ffn requires a joint reader")
    if evidence["reader_all_rivers"] and (not ffn or (depth or 0) < 2):
        raise ValueError("--reader-all-rivers requires at least two joint FFN layers")
    if evidence["reader_counts_only"] and (depth is None or evidence["hand_ron"]):
        raise ValueError(
            "--reader-counts-only requires a joint reader without --hand-ron"
        )
    if evidence["early_faces"] and not evidence["reader_counts_only"]:
        raise ValueError("--early-faces requires --reader-counts-only")
    if evidence["pair_hands"] and not evidence["opponent_style"]:
        raise ValueError("--pair-hands requires --opponent-style")
    if evidence["pair_melds"] and not evidence["pair_hands"]:
        raise ValueError("--pair-melds requires --pair-hands")
    public = evidence["public_interaction"]
    if evidence["detailed_routes"] and not public:
        raise ValueError("--detailed-routes requires --public-interaction")
    if evidence["dora_profiles"] and not public:
        raise ValueError("--dora-profiles requires --public-interaction")
    if evidence["public_hybrid"] and not evidence["public_latent"]:
        raise ValueError("--public-hybrid requires --public-latent")
    if evidence["public_latent"] and not evidence["actor_placement"]:
        raise ValueError(
            "--public-latent requires --actor-placement and --public-interaction"
        )
    if evidence["actor_placement"] and not public:
        raise ValueError("--actor-placement requires --public-interaction")
    if public and (
        any(evidence[k] for k in PRIVATE_OPTIONS)
        or not (
            evidence["placement_outcomes"]
            and evidence["early_faces"]
            and evidence["reader_passage"]
            and not evidence["actor_seat_latent"]
            and ffn
        )
    ):
        raise ValueError(
            "public interaction needs FTT placement without private pair inputs"
        )
    if evidence["placement_outcomes"] and not (
        (public or evidence["action_outcomes"]) and evidence["rival_settlement"]
    ):
        raise ValueError(
            "--placement-outcomes requires --action-outcomes and --rival-settlement"
        )
    if evidence["pair_input_mlp"] and not evidence["pair_hands"]:
        raise ValueError("--pair-input-mlp requires --pair-hands")
    if evidence["matchup_forecast"] and not evidence["opponent_style"]:
        raise ValueError("--matchup-forecast requires --opponent-style")
    if (
        evidence["rival_settlement"]
        and not public
        and not (evidence["matchup_forecast"] and evidence["pair_hands"])
    ):
        raise ValueError(
            "--rival-settlement requires --matchup-forecast and --pair-hands"
        )
    if evidence["action_outcomes"] and not evidence["opponent_style"]:
        raise ValueError("--action-outcomes requires --opponent-style")
    if evidence["opponent_style"] and (
        not evidence["reader_counts_only"] or not ffn or (depth or 0) < 2
    ):
        raise ValueError(
            "--opponent-style requires --reader-counts-only and at least two joint FFN layers"
        )
    if evidence["hand_ron"] and (not ffn or (depth or 0) < 2):
        raise ValueError("--hand-ron requires at least two joint FFN layers")
    if saved and depth is not None and ffn != saved.get("reader_ffn", False):
        raise ValueError("changing the seat-and-face FFN requires a new run")
    oracle = getattr(args, "oracle_forecast", None)
    if oracle is None:
        oracle = saved.get("oracle_forecast", mode == "vrpo" and not saved)
    direct = getattr(args, "oracle_risk", None)
    if direct is None:
        direct = saved.get("oracle_risk", evidence["oracle_predictor"])
    if evidence["rival_shape"] and (not oracle or evidence["oracle_predictor"]):
        raise ValueError(
            "--rival-shape requires --oracle-forecast and --no-oracle-predictor"
        )
    if evidence["oracle_draws"] and (not oracle or evidence["oracle_predictor"]):
        raise ValueError(
            "--oracle-draws requires --oracle-forecast and --no-oracle-predictor"
        )
    if direct and not evidence["oracle_predictor"]:
        raise ValueError("--oracle-risk requires --oracle-predictor")
    if saved and (
        oracle != saved.get("oracle_forecast", False)
        or direct != saved.get("oracle_risk", evidence["oracle_predictor"])
    ):
        raise ValueError("changing oracle inputs requires a new run")
    if (oracle or not direct) and mode != "vrpo":
        raise ValueError("oracle inputs require VRPO in a new run")
    pure = (
        mode == "vrpo"
        or getattr(args, "self_play_only", None)
        or saved.get("self_play_only", False)
    )
    share = getattr(args, "prism_step_share", None)
    if share is None:
        share = saved.get("prism_step_share", 0.0)
    off = getattr(args, "no_normal_prism", None) or saved.get("no_normal_prism", False)
    if saved and off != saved.get("no_normal_prism", False):
        raise ValueError("changing PRISM requires a new run")
    if mode == "vrpo" and (
        not large or args.replay_capacity or saved.get("replay_capacity")
    ):
        raise ValueError(
            "VRPO needs --profile large with device rollouts and replay disabled"
        )
    if not 0 <= share < 1:
        raise ValueError("invalid PRISM step share")
    if saved and (
        pure != saved.get("self_play_only", False)
        or share != saved.get("prism_step_share", 0.0)
    ):
        raise ValueError(
            "changing critic, opponents or branch budget requires a new run"
        )
    rollin = getattr(args, "prism_rollin", None)
    if rollin is None:
        rollin = saved.get(
            "prism_rollin",
            bool(large and not saved and not off and not args.replay_capacity),
        )
    if rollin and (not large or off or args.replay_capacity):
        raise ValueError("roll-in needs large WU with normal PRISM and device rollouts")
    if saved and rollin != saved.get("prism_rollin", False):
        raise ValueError("changing roll-in requires a new run")
    config = {
        **evidence,
        "prism_rollin": rollin,
        "no_normal_prism": off,
        "critic_mode": mode,
        "reader_layers": depth,
        "reader_ffn": ffn,
        "oracle_forecast": oracle,
        "oracle_risk": direct,
        "self_play_only": pure,
        "prism_step_share": share,
        "ron_distribution": prices,
        "input_width": input_width,
        "arch": architecture(arch),
        "profile": profile,
        "shards": shards,
        "tables_per_gpu": (args.tables_per_gpu or saved.get("tables_per_gpu", default))
        if large
        else None,
        "drill_multiplier": (args.drill_multiplier or saved.get("drill_multiplier", 1))
        if large
        else None,
        "jax_tables": None,  # preserve the existing native run manifest
    }
    if saved and any(
        saved.get(k, v) != v
        for k, v in config.items()
        if not (elastic and k == "shards")
        and k not in UPGRADES
        and k not in EVENT_RATES
    ):
        raise ValueError(
            "WU settings changed. Choose a new --out or resume without overrides"
        )
    if large:
        config.update(scale.schedule_config(args, mode, saved, completed))
        if (
            not saved
            and elastic
            and getattr(args, "ftt_model", False)
            and config["wu_matches"] >= scale.FTT_FIRST_GOAL
            and config["wu_eval_through"] is None
        ):
            config["wu_eval_through"] = scale.FTT_FIRST_GOAL
        packing = saved.get("wu_packing", "")
        factor = getattr(args, "practice_pack", None)
        if elastic and factor is None:
            factor = int(packing.rsplit(",", 1)[-1].split("x")[1]) if packing else 1
        if factor is not None and (
            "schedule" not in saved or completed < len(saved["schedule"])
        ):
            packing = repack(packing, completed, factor, count if elastic else None)
        config["wu_packing"] = packing
        if (
            elastic
            and config["wu_matches"] == scale.MAHJAX_MATCHES
            and config["wu_eval_through"] == scale.FTT_FIRST_GOAL
            and config["wu_arena_align_from"] is None
        ):
            played = scale.FTT_FIRST_GOAL
            if completed:
                counts = scale.match_counts(
                    scale.schedule_tables(config),
                    config["drill_multiplier"],
                    **scale.plan_options(config),
                )
                played = max(played, counts[completed - 1])
            target = (played // scale.MATCHES + 1) * scale.MATCHES
            if target < config["wu_matches"]:
                config["wu_arena_align_from"] = target
        for key, choices in LIMITS.items():
            value = getattr(args, key, None)
            if value is None:
                value = saved.get(
                    key, 0 if key.endswith("_tables_per_gpu") else PRISM_BATCH
                )
            if value not in choices:
                raise ValueError(f"invalid WU {key}")
            config[key] = value
        config["normal_ppo"] = getattr(args, "normal_ppo", None) or saved.get(
            "normal_ppo", "original" if saved else "mahjax"
        )
        if config["normal_ppo"] not in ("original", "mahjax"):
            raise ValueError("invalid normal PPO schedule")
        config["practice_minibatch"] = getattr(
            args, "practice_minibatch", None
        ) or saved.get("practice_minibatch", scale.PPO_BATCH)
        if config["practice_minibatch"] not in scale.PRACTICE_BATCHES:
            raise ValueError("invalid practice PPO minibatch")
        # This is a runtime limit. Keep the logical optimizer batch and
        # rollout schedule unchanged, including across checkpoint resumes.
        config["ppo_microbatch"] = getattr(args, "ppo_microbatch", None) or (
            count * 1024 if elastic else saved.get("ppo_microbatch", MICRO_BATCH)
        )
        if config["ppo_microbatch"] not in MICRO_BATCHES:
            raise ValueError("invalid PPO microbatch")
        previous = saved.get(
            "replay_capacity", LEGACY_REPLAY if saved else DEFAULT_REPLAY
        )
        capacity = previous if args.replay_capacity is None else args.replay_capacity
        if saved and not previous and capacity:
            raise ValueError("use a new run when enabling replay")
        if saved and capacity < previous:
            raise ValueError("cannot shrink a running predictor replay")
        config["replay_capacity"] = capacity
        default = 4 if config["replay_capacity"] > LEGACY_REPLAY else 0
        half = args.replay_half_life
        if half is None:
            half = (
                default
                if capacity > previous and previous == LEGACY_REPLAY
                else saved.get("replay_half_life", default)
            )
        if half and config["replay_capacity"] <= LEGACY_REPLAY:
            raise ValueError("recency needs expanded replay")
        if (
            "replay_half_life" in saved
            and half != saved["replay_half_life"]
            and (previous != LEGACY_REPLAY or previous == capacity)
        ):
            raise ValueError("cannot change replay half-life on resume")
        config["replay_half_life"] = half
    return config


def policy_flags(config):
    """Preserve recipe defaults when the fleet is invoked without overrides."""
    result = []
    for key in LEGACY_EVIDENCE:
        if config.get(key) is not None:
            result.append(("--" if config[key] else "--no-") + key.replace("_", "-"))
    for key in (
        "input_width",
        "critic_mode",
        "prism_step_share",
        "league_size",
        *EVENT_RATES,
    ):
        if config.get(key) is not None:
            result += ["--" + key.replace("_", "-"), str(config[key])]
    if config.get("reader_layers") is not None:
        result += ["--reader-layers", str(config["reader_layers"])]
    elif config.get("legacy_reader") or "profile" in config:
        result.append("--legacy-reader")
    if config.get("reader_ffn") is not None:
        result.append("--reader-ffn" if config["reader_ffn"] else "--no-reader-ffn")
    if config.get("oracle_forecast"):
        result.append("--oracle-forecast")
    if config.get("oracle_risk") is False:
        result.append("--no-oracle-risk")
    if config.get("ron_distribution") is not None:
        result.append(
            "--ron-distribution"
            if config["ron_distribution"]
            else "--no-ron-distribution"
        )
    if config.get("no_normal_prism"):
        result += ["--no-normal-prism"]
    if config.get("prism_rollin"):
        result += ["--prism-rollin"]
    return result


def flags(config):
    result = policy_flags(config)
    if config.get("self_play_only"):
        result += ["--league-size", "0"]
    if config["profile"] == "large":
        result += [
            "--wu-tables",
            str(scale.schedule_tables(config)),
            "--wu-drills",
            str(config["drill_multiplier"]),
            "--aux-replay",
            str(config.get("replay_capacity", LEGACY_REPLAY)),
            "--replay-half-life",
            str(config.get("replay_half_life", 0)),
        ]
        if config.get("wu_packing"):
            result += ["--wu-packing", config["wu_packing"]]
    result += scale.schedule_flags(config)
    result += ["--wu-arch", json.dumps(config["arch"], sort_keys=True)]
    return result
