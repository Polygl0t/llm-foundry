"""
Reward Model Training Pipeline

Implements reward modeling for preference datasets using the TRL RewardTrainer.

Expected Dataset Format:
{
    "chosen": "Preferred response",
    "rejected": "Less preferred response"
}

Or with an explicit prompt:
{
    "prompt": "User question or instruction",
    "chosen": "Preferred response",
    "rejected": "Less preferred response"
}

Or with conversation history:
{
    "chosen": [
        {"role": "user", "content": "Question"},
        {"role": "assistant", "content": "Good response"}
    ],
    "rejected": [
        {"role": "user", "content": "Question"},
        {"role": "assistant", "content": "Bad response"}
    ]
}

Usage:
    python reward_trainer.py \\
        --train_dataset_dir data/preferences.jsonl \\
        --model_name_or_path Qwen/Qwen3-0.6B \\
        --checkpoint_dir checkpoints/reward-model \\
        --per_device_train_batch_size 4 \\
        --num_train_epochs 1
"""

import argparse
import os

import torch
import trl
from datasets import DatasetDict
from utils import (
    add_common_trainer_args,
    get_logger,
    load_and_shuffle_dataset,
    load_tokenizer,
    resolve_checkpoint_path,
    resolve_warmup,
    run_training,
    setup_distributed_state,
    split_dataset_from_args,
)


def uses_conversational_format(dataset):
    """Return True when the dataset stores prompt/chosen/rejected as messages."""
    sample = dataset["train"][0] if isinstance(dataset, DatasetDict) else dataset[0]

    for field_name in ("prompt", "chosen", "rejected"):
        value = sample.get(field_name)
        if isinstance(value, list) and value:
            first_item = value[0]
            if isinstance(first_item, dict) and "role" in first_item and "content" in first_item:
                return True

    return False


def main(args):
    logger = get_logger("Reward-Trainer")

    # Initialize the partial state for distributed training
    state, master_process = setup_distributed_state(logger)

    dataset = load_and_shuffle_dataset(args, state, logger)

    dataset = split_dataset_from_args(dataset, args, master_process, state)

    if isinstance(dataset, DatasetDict):
        train_dataset, eval_dataset = dataset["train"], dataset.get("test")
    else:
        train_dataset, eval_dataset = dataset, None
    has_eval = eval_dataset is not None

    tokenizer = load_tokenizer(
        args.model_name_or_path,
        args.max_length,
        args.cache_dir,
        args.chat_template_path,
        allow_eos_pad_token=True,
        require_chat_template=False,
    )

    if uses_conversational_format(dataset) and tokenizer.chat_template is None:
        raise ValueError(
            "Conversational reward datasets require a tokenizer chat template. "
            "Provide --chat_template_path or use a tokenizer with a built-in chat template."
        )

    jobid = os.getenv("SLURM_JOB_ID", "local")
    os.environ["WANDB_PROJECT"] = args.wandb_project

    model_dtype = torch.bfloat16 if args.bf16 else torch.float32

    resolve_warmup(args, master_process, logger)

    # See https://huggingface.co/docs/trl/en/reward_trainer#trl.RewardConfig
    # See https://huggingface.co/docs/transformers/main/en/main_classes/trainer#transformers.TrainingArguments
    training_args = trl.RewardConfig(
        output_dir=args.checkpoint_dir,
        max_length=args.max_length,
        dataset_num_proc=args.num_proc,
        center_rewards_coefficient=args.center_rewards_coefficient,
        model_init_kwargs={
            "cache_dir": args.cache_dir,
            "attn_implementation": args.attn_implementation,
            "dtype": model_dtype,
            "trust_remote_code": True,
            "device_map": {"": state.device},
            "use_cache": not args.gradient_checkpointing,
        },
        gradient_checkpointing=args.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False}
        if torch.cuda.device_count() > 1 and args.gradient_checkpointing
        else None,
        seed=args.seed,
        eval_strategy="steps" if has_eval else "no",
        save_strategy="steps",
        eval_steps=args.eval_steps if has_eval else None,
        save_steps=args.save_steps,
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
        include_num_input_tokens_seen=True,
        hub_private_repo=True,
        run_name=f"{args.model_name_or_path.split('/')[-1]}-jobid-{jobid}-bs-{args.per_device_train_batch_size}-acumulation-{args.gradient_accumulation_steps}-ngpu-{torch.cuda.device_count()}-epochs-{args.num_train_epochs}",
    )

    # See https://huggingface.co/docs/trl/en/reward_trainer#trl.RewardTrainer
    trainer = trl.RewardTrainer(
        model=args.model_name_or_path,
        processing_class=tokenizer,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
    )

    state.wait_for_everyone()
    if torch.distributed.is_initialized():
        torch.distributed.barrier()

    checkpoint_path = None
    if args.resume_from_checkpoint:
        checkpoint_path = resolve_checkpoint_path(
            args.resume_from_checkpoint, master_process, logger
        )

    run_training(trainer, checkpoint_path, args.checkpoint_dir, master_process, logger)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    add_common_trainer_args(parser)

    parser.add_argument(
        "--max_length",
        type=int,
        default=4096,
        help="Maximum sequence length for tokenization / model.",
    )
    parser.add_argument(
        "--center_rewards_coefficient",
        type=float,
        default=1e-2,
        help="Auxiliary coefficient that encourages reward scores to stay centered around zero.",
    )

    args = parser.parse_args()
    main(args)
