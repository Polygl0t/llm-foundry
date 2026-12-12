import json


def add_common_gym_args(
    parser,
    *,
    output_help="Path to output JSON/JSONL file.",
    verbose_help="Print detailed validation warnings.",
):
    parser.add_argument("--output_file", type=str, required=True, help=output_help)
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42).",
    )
    parser.add_argument("--verbose", action="store_true", help=verbose_help)


def validate_prompt(sample) -> list[str]:
    return [] if sample.get("prompt", "").strip() else ["Empty prompt"]


def validate_verifier_kwargs_length(sample, *, include_lengths=False) -> list[str]:
    verifier_count = len(sample.get("verifier_id_list", []))
    kwargs_count = len(sample.get("kwargs", []))
    if verifier_count == kwargs_count:
        return []
    if include_lengths:
        return [f"verifier_id_list length ({verifier_count}) != kwargs length ({kwargs_count})"]
    return ["verifier_id_list and kwargs length mismatch"]


def validate_base_sample(sample) -> list[str]:
    issues = validate_prompt(sample)
    if not sample.get("verifier_id_list"):
        issues.append("Empty verifier_id_list")
    issues.extend(validate_verifier_kwargs_length(sample))
    return issues


def count_sample_issues(samples, validator, *, verbose=False) -> int:
    total_issues = 0
    for sample in samples:
        issues = validator(sample)
        if issues:
            total_issues += len(issues)
            if verbose:
                print(f"  ID {sample['id']}: {issues}")
    return total_issues


def write_samples(samples, output_path):
    use_jsonl = output_path.suffix.lower() == ".jsonl"
    with open(output_path, "w", encoding="utf-8") as output_file:
        if use_jsonl:
            for sample in samples:
                output_file.write(json.dumps(sample, ensure_ascii=False) + "\n")
        else:
            json.dump(samples, output_file, ensure_ascii=False, indent=2)

    fmt = "JSONL" if use_jsonl else "JSON"
    print(f"\nOutput written to: {output_path} ({fmt})")
