"""
Constitutional AI (CAI) Synthetic Data Generation Pipeline

This script generates synthetic training data using constitution-based prompting with Hugging Face models
and vLLM. It follows the Constitutional AI approach where model outputs are guided by predefined
principles/rules specified in a constitution file. It supports optional critique and revision loops to refine
the generated responses.

Example usage:
    python generate_cai.py \\
        --model_name_or_path Qwen/Qwen3-0.6B \\
        --dataset_path data/prompts.jsonl \\
        --prompt_column instruction \\
        --constitution_file constitutions/helpful_honest.md \\
        --output_dir outputs/cai_data \\
        --output_file synthetic.jsonl \\
        --enable_thinking \\
        --max_length 1024 \\
        --temperature 0.7 \\
        --enable_critique \\
        --max_revisions 1
"""

import argparse

from utils import (
    DatasetLoader,
    add_common_generation_args,
    build_sampling_params,
    get_logger,
    load_model_and_tokenizer,
    prepare_output_file,
    run_cai_rollouts,
    setup_triton_cache,
)


def main(args):
    # Get a logger for our script.
    logger = get_logger("CAIGenerator")
    logger.info("Starting CAI synthesis!")

    # Setup the Triton cache.
    setup_triton_cache()

    # Load model and tokenizer.
    tokenizer, model = load_model_and_tokenizer(
        model_name_or_path=args.model_name_or_path,
        cache_dir=args.cache_dir,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
    )

    sampling_params = build_sampling_params(args, tokenizer)

    # Read the Constitution file
    with open(args.constitution_file) as f:
        system_prompt = f.read()
    logger.info(f"Used Constitution:\n{'#' * 50}\n{system_prompt}\n{'#' * 50}")

    file_path, row_start = prepare_output_file(args)

    logger.info("Starting synthesis process...")
    logger.info(f"Generator: {args.model_name_or_path}")
    logger.info(f"Dataset: {args.dataset_path}")
    logger.info(f"Starting from row: {row_start}")

    # Load dataset
    dataset = DatasetLoader(
        path=args.dataset_path,
        cache_dir=args.cache_dir,
        seed=args.seed,
        split=args.dataset_split,
        subset=args.dataset_subset,
    ).load()
    logger.info(f"Loaded dataset with {len(dataset)} samples.")

    # Process each sample
    for counter, sample in enumerate(dataset):
        if counter < row_start:
            continue

        run_cai_rollouts(
            sample,
            counter,
            prompt_column=args.prompt_column,
            metadata_columns=args.metadata_columns,
            model=model,
            tokenizer=tokenizer,
            sampling_params=sampling_params,
            file_path=file_path,
            system=system_prompt,
            prompt_prefix=args.prompt_prefix,
            prompt_suffix=args.prompt_suffix,
            max_chunk_size=args.max_chunk_size,
            enable_thinking=args.enable_thinking,
            enable_critique=args.enable_critique,
            max_revisions=args.max_revisions,
            track_vram=args.track_vram,
        )

    logger.info("Synthesis completed successfully!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    add_common_generation_args(parser, thinking_help="Enable thinking mode.")
    parser.add_argument(
        "--prompt_column",
        type=str,
        required=True,
        help="Column in the dataset containing the prompt/instruction.",
    )
    parser.add_argument(
        "--constitution_file",
        type=str,
        default="./constitution.md",
        help="Path to the constitution file.",
    )
    parser.add_argument(
        "--enable_critique",
        action="store_true",
        help="Enable constitutional critique and revision loop.",
    )
    parser.add_argument(
        "--max_revisions",
        type=int,
        default=1,
        help="Maximum number of critique/revision iterations.",
    )

    args = parser.parse_args()

    main(args)
