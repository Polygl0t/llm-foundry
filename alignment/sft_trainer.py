"""
Supervised Fine-Tuning (SFT) Trainer for Large Language Models

This script fine-tunes LLMs using the Hugging Face Transformers and TRL libraries.

Expected Dataset Format (always RAW; tokenising and packing are left to TRL):
{
    "messages": [
        {"role": "user", "content": "User message here."},
        {"role": "assistant", "content": "Assistant response here."},
        ...
    ]
}

Example usage:
    python sft_trainer.py \\
        --model_name_or_path meta-llama/Llama-3.1-8B \\
        --train_dataset_dir data/train \\
        --checkpoint_dir checkpoints/llama-sft \\
        --max_length 4096 \\
        --packing --assistant_only_loss \\
        --per_device_train_batch_size 4 \\
        --gradient_accumulation_steps 4 \\
        --learning_rate 3e-4 \\
        --num_train_epochs 3 \\
        --bf16 --gradient_checkpointing

"""

import argparse
import os

import torch
import trl
from datasets import DatasetDict
from router_aux_loss import estimate_aux_loss_memory
from utils import (
    add_common_trainer_args,
    device_map_for,
    get_logger,
    is_fsdp_enabled,
    load_and_shuffle_dataset,
    load_tokenizer,
    resolve_checkpoint_path,
    resolve_warmup,
    run_training,
    setup_distributed_state,
    split_dataset_from_args,
    validate_fsdp_export,
)


def main(args):
    logger = get_logger("SFT-Trainer")

    # Initialize the partial state for distributed training
    state, master_process = setup_distributed_state(logger)

    # Log what FSDP will do and refuse configurations whose export would be empty
    fsdp_enabled = is_fsdp_enabled(state)
    validate_fsdp_export(state, logger)

    dataset = load_and_shuffle_dataset(args, state, logger)

    # Split the dataset into train and test sets if a test size is specified
    dataset = split_dataset_from_args(dataset, args, master_process, state)

    # Load the tokenizer and validate it
    tokenizer = load_tokenizer(
        args.model_name_or_path, args.max_length, args.cache_dir, args.chat_template_path
    )

    # This filter drops samples that exceed max_length once the chat template is applied, which
    # would otherwise be truncated during packing.
    def filter_by_length(example):
        """Apply chat template and check if token count exceeds max_length.
        Also filters out samples where the last message is not from the assistant.
        """
        try:
            # Check if the last message is from the assistant
            # This will prevent issues with samples that do not have an assistant response
            if not example["messages"] or example["messages"][-1]["role"] != "assistant":
                return False

            token_ids = tokenizer.apply_chat_template(
                example["messages"],
                tokenize=True,
                add_generation_prompt=False,
                return_dict=False,
            )
            # Return True to keep the sample, False to filter it out
            return len(token_ids) <= args.max_length
        except Exception as e:
            logger.warning(f"Error processing sample: {e}")
            return False

    # Only main process runs the filter; others wait and load from cache
    if master_process:
        dataset = dataset.filter(
            filter_by_length,
            num_proc=args.num_proc,
            load_from_cache_file=True,
            desc=f"Filtering samples exceeding {args.max_length} tokens",
        )
        sizes = (
            ", ".join(f"{name}={split.num_rows:,}" for name, split in dataset.items())
            if isinstance(dataset, DatasetDict)
            else f"{dataset.num_rows:,}"
        )
        logger.info(f"Rows kept after the >{args.max_length}-token filter: {sizes}")

    # Wait for main process to finish filtering
    state.wait_for_everyone()

    # Non-main processes reload from cache
    if not master_process:
        dataset = dataset.filter(
            filter_by_length,
            num_proc=args.num_proc,
            load_from_cache_file=True,  # Will load from cache created by main process
            desc=f"Filtering samples exceeding {args.max_length} tokens",
        )

    if isinstance(dataset, DatasetDict):
        train_dataset, eval_dataset = dataset["train"], dataset.get("test")
    else:
        train_dataset, eval_dataset = dataset, None
    has_eval = eval_dataset is not None

    # Get the job ID from the environment variable or set it to "local" if not available
    jobid = os.getenv("SLURM_JOB_ID", "local")

    # Set the `WANDB_PROJECT` to args.wandb_project
    os.environ["WANDB_PROJECT"] = args.wandb_project

    resolve_warmup(args, master_process, logger)

    # See https://huggingface.co/docs/trl/main/en/sft_trainer#trl.SFTConfig
    # See https://huggingface.co/docs/transformers/main/en/main_classes/trainer#transformers.TrainingArguments
    training_args = trl.SFTConfig(
        model_init_kwargs={
            "cache_dir": args.cache_dir,
            "attn_implementation": args.attn_implementation,
            "dtype": torch.bfloat16 if args.bf16 else torch.float32,
            "trust_remote_code": True,
            "device_map": device_map_for(state),
            "use_cache": not args.gradient_checkpointing,  # Disable cache if using gradient checkpointing
        },
        output_dir=args.checkpoint_dir,
        max_length=args.max_length,
        router_aux_loss_coef=args.router_aux_loss_coef,
        assistant_only_loss=args.assistant_only_loss,
        eos_token=tokenizer.eos_token,
        dataset_num_proc=args.num_proc,
        dataloader_num_workers=args.dataloader_num_workers,
        shuffle_dataset=args.shuffle_dataset,
        use_liger_kernel=args.use_liger_kernel,
        activation_offloading=args.activation_offloading,
        gradient_checkpointing=args.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False}
        if torch.cuda.device_count() > 1 and args.gradient_checkpointing
        else None,
        packing=args.packing,  # Enable packing to optimize training (see https://huggingface.co/docs/trl/main/en/sft_trainer#packing-dataset)
        packing_strategy="bfd",  # Best-Fit Decreasing packing strategy (good default)
        seed=args.seed,
        eval_strategy="steps" if has_eval else "no",
        save_strategy="steps",
        eval_steps=args.eval_steps if has_eval else None,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        logging_steps=args.logging_steps,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        adam_beta1=args.adam_beta1,
        adam_beta2=args.adam_beta2,
        adam_epsilon=args.adam_epsilon,
        max_grad_norm=args.max_grad_norm,
        lr_scheduler_type=args.lr_scheduler_type,
        warmup_steps=args.warmup_steps,
        num_train_epochs=args.num_train_epochs,
        max_steps=-1 if args.max_steps is None else args.max_steps,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size if has_eval else None,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        ddp_find_unused_parameters=args.ddp_find_unused_parameters
        if torch.cuda.device_count() > 1
        else None,
        bf16=args.bf16,
        tf32=args.tf32,
        hub_token=args.hub_token,
        hub_model_id=args.hub_model_id,
        push_to_hub=bool(args.hub_token is not None and args.hub_model_id is not None),
        report_to=args.report_to,
        pad_to_multiple_of=args.pad_to_multiple_of,
        include_num_input_tokens_seen=True,
        hub_private_repo=True,  # If you want to push to a private repo
        run_name=f"{args.model_name_or_path.split('/')[-1]}-jobid-{jobid}-bs-{args.per_device_train_batch_size}-acumulation-{args.gradient_accumulation_steps}-ngpu-{torch.cuda.device_count()}-epochs-{args.num_train_epochs}",
    )

    # See https://huggingface.co/docs/trl/main/en/sft_trainer#trl.SFTTrainer
    trainer = trl.SFTTrainer(
        model=args.model_name_or_path,
        processing_class=tokenizer,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
    )

    if master_process:
        estimated = estimate_aux_loss_memory(trainer.model, args.max_length)
        if args.router_aux_loss_coef and estimated is not None:
            one_hot, routing, logits = estimated
            logger.info(
                f"MoE router aux loss: coefficient={args.router_aux_loss_coef:g} over "
                f"{args.max_length:,} tokens would need {one_hot:.1f} GiB (one_hot) + "
                f"{routing:.1f} GiB (routing weights) + {logits:.1f} GiB (retained router "
                "logits) with transformers' implementation; the memory-efficient one is "
                "installed by run_training() and only allocates the last item."
            )

    # Make sure every process is synced before training
    state.wait_for_everyone()
    if torch.distributed.is_initialized():
        torch.distributed.barrier()

    checkpoint_path = None
    if args.resume_from_checkpoint:
        checkpoint_path = resolve_checkpoint_path(
            args.resume_from_checkpoint, master_process, logger, fsdp_enabled=fsdp_enabled
        )

    # Start training, save final model (or 'last' on error)
    run_training(
        trainer,
        checkpoint_path,
        args.checkpoint_dir,
        master_process,
        logger,
        freeze_router=args.freeze_router,
    )
    # Done!


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    add_common_trainer_args(parser)

    parser.add_argument(
        "--dataloader_num_workers",
        type=int,
        default=0,
        help=(
            "Worker processes per rank for the training DataLoader. 0 collates in the "
            "main process, on the critical path between steps."
        ),
    )
    # Tokenization / packing / padding
    parser.add_argument(
        "--max_length",
        type=int,
        default=4096,
        help="Maximum sequence length for tokenization / model.",
    )
    parser.add_argument(
        "--packing",
        action="store_true",
        help="If set, the dataset will be packed to optimize training. This is useful for large datasets.",
    )
    parser.add_argument(
        "--pad_to_multiple_of",
        type=int,
        default=32,
        help="Pad sequences to a multiple of this value.",
    )
    # Loss configuration
    # The `assistant_only_loss` requires that the chat template supports returning the assistant tokens mask via the {% generation %} keyword.
    parser.add_argument(
        "--assistant_only_loss",
        action="store_true",
        help="If set, the loss will only be computed on the assistant's responses, ignoring the user inputs.",
    )
    # Training and optimizer
    parser.add_argument(
        "--save_total_limit",
        type=int,
        default=None,
        help=(
            "Maximum number of `checkpoint-*` directories kept in --checkpoint_dir; the "
            "oldest are deleted as new ones are written (the best one is always kept). "
            "None (default) keeps every checkpoint."
        ),
    )
    # Precision / performance
    parser.add_argument(
        "--activation_offloading",
        action="store_true",
        help="Use activation offloading to CPU to save GPU memory. This will slow down training but reduce memory usage.",
    )
    # Experimental / other
    parser.add_argument(
        "--use_liger_kernel",
        action="store_true",
        help="Use the Liger kernel for training. This is an experimental feature that may improve performance on some GPUs.",
    )
    parser.add_argument(
        "--router_aux_loss_coef",
        type=float,
        default=0.0,
        help=("Coefficient of the MoE load-balancing auxiliary loss (default 0.0)."),
    )
    parser.add_argument(
        "--freeze_router",
        action="store_true",
        help=(
            "Freeze the MoE router/gate parameters (preserves the pretrained routing function; "
            "no effect on dense models)."
        ),
    )

    args = parser.parse_args()

    main(args)
