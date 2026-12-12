"""
General-Purpose Synthetic Text Generation Pipeline with vLLM

This script generates synthetic text samples using Hugging Face language models and vLLM for
high-throughput inference.

Example usage:
    python generate.py \\
        --model_name_or_path Qwen/Qwen3-0.6B \\
        --dataset_path data/seed_texts.jsonl \\
        --text_column text \\
        --system "Summarize the following text." \\
        --output_dir outputs/synthetic \\
        --output_file generated.jsonl \\
        --max_length 512
"""

import argparse

from utils import (
    DatasetLoader,
    add_common_generation_args,
    build_sampling_params,
    get_logger,
    load_model_and_tokenizer,
    prepare_output_file,
    run_rollouts,
    setup_triton_cache,
)


def main(args):
    # Get a logger for our script.
    logger = get_logger("SyntheticGenerator")
    logger.info("Starting synthesis!")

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

        run_rollouts(
            sample,
            counter,
            text_column=args.text_column,
            metadata_columns=args.metadata_columns,
            model=model,
            tokenizer=tokenizer,
            sampling_params=sampling_params,
            file_path=file_path,
            system=args.system,
            prompt_prefix=args.prompt_prefix,
            prompt_suffix=args.prompt_suffix,
            max_chunk_size=args.max_chunk_size,
            chunk_once=args.chunk_once,
            track_vram=args.track_vram,
            enable_thinking=args.enable_thinking,
        )

    logger.info("Synthesis completed successfully!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    add_common_generation_args(parser)
    parser.add_argument(
        "--text_column",
        type=str,
        required=True,
        help="Column in the dataset containing the seed text.",
    )
    parser.add_argument(
        "--chunk_once", action="store_true", help="Chunk the text and only use the first chunk."
    )
    parser.add_argument(
        "--system", type=str, default="", help="System message to prepend to the input."
    )
    args = parser.parse_args()

    main(args)
