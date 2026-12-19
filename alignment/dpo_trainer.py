"""
Direct Preference Optimization (DPO) Training Pipeline

Implements DPO training for aligning language models with human preferences using the
TRL (Transformer Reinforcement Learning) library.

Expected Dataset Format:
{
    "prompt": "User question or instruction",
    "chosen": [{"role": "assistant", "content": "Good response"}],
    "rejected": [{"role": "assistant", "content": "Bad response"}]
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
    # Basic DPO training
    python dpo_trainer.py \\
        --train_dataset_dir data/preferences.jsonl \\
        --model_name_or_path meta-llama/Llama-3.2-3B-Instruct \\
        --checkpoint_dir checkpoints/ \\
        --loss_type sigmoid --beta 0.1 \\
        --per_device_train_batch_size 4 \\
        --num_train_epochs 1

"""

import argparse
import os

import torch
import transformers
import trl
from datasets import DatasetDict
from utils import (
    add_common_trainer_args,
    device_map_for,
    fsdp_cpu_ram_efficient_loading,
    fsdp_version,
    get_logger,
    has_column,
    install_trl_fsdp_auto_wrap,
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

LOSS_DESCRIPTIONS = {
    "sigmoid": "sigmoid loss from the original DPO paper.",
    "hinge": "hinge loss on the normalized likelihood from the SLiC paper.",
    "ipo": "IPO loss from the IPO paper.",
    "exo_pair": "pairwise EXO loss from the EXO paper.",
    "nca_pair": "pairwise NCA loss from the NCA paper.",
    "robust": "unbiased estimate of the DPO loss that is robust to preference noise from the Robust DPO paper.",
    "bco_pair": "pairwise BCO loss from the BCO paper.",
    "sppo_hard": "SPPO loss with hard label from the SPPO paper.",
    "aot": "AOT loss for paired datasets from the AOT paper.",
    "aot_pair": "AOT loss for unpaired datasets from the AOT paper.",
    "discopop": "DiscoPOP (a.k.a Log-Ratio Modulated Loss, LRML) loss from the DiscoPOP paper.",
    "apo_zero": "APO-zero loss from the APO paper.",
    "apo_down": "APO-down loss from the APO paper.",
    "sft": "Negative log-likelihood loss (standard supervised fine-tuning loss).",
}


def load_dpo_model(path, model_kwargs, *, load_weights):
    if load_weights:
        return transformers.AutoModelForCausalLM.from_pretrained(path, **model_kwargs)

    from accelerate import init_empty_weights
    from transformers.initialization import no_init_weights

    config = transformers.AutoConfig.from_pretrained(
        path,
        cache_dir=model_kwargs["cache_dir"],
        trust_remote_code=model_kwargs["trust_remote_code"],
    )
    config.use_cache = model_kwargs["use_cache"]
    # Keep non-persistent buffers such as rotary embeddings initialized for FSDP2.
    with init_empty_weights(include_buffers=False), no_init_weights():
        model = transformers.AutoModelForCausalLM.from_config(
            config,
            attn_implementation=model_kwargs["attn_implementation"],
            dtype=model_kwargs["dtype"],
            trust_remote_code=model_kwargs["trust_remote_code"],
        )
    model.tie_weights()
    return model


class RamEfficientDPOTrainer(trl.DPOTrainer):
    def _prepare_for_training(self, max_steps, train_dataloader, resume_from_checkpoint):
        from accelerate.utils import DynamoBackend
        from accelerate.utils.fsdp_utils import fsdp2_apply_ac, fsdp2_prepare_model
        from torch.distributed.fsdp import FSDPModule

        accelerator = self.accelerator
        if not accelerator.is_fsdp2:
            raise RuntimeError(
                "DPO CPU RAM-efficient loading requires an active FSDP2 accelerator."
            )
        if accelerator.state.dynamo_plugin.backend != DynamoBackend.NO:
            raise RuntimeError(
                "DPO CPU RAM-efficient FSDP2 loading does not support Dynamo compilation."
            )

        policy = self.model
        if not isinstance(policy, FSDPModule):
            if self.optimizer is not None:
                raise RuntimeError(
                    "The FSDP2 policy must be sharded before creating its optimizer."
                )
            if accelerator.state.fsdp_plugin.activation_checkpointing:
                accelerator.state.fsdp_plugin.set_auto_wrap_policy(policy)
                policy = fsdp2_apply_ac(accelerator, policy)
            self.model = self.model_wrapped = policy = fsdp2_prepare_model(accelerator, policy)

        # Accelerate normally remaps optimizer parameters by data pointer after sharding.
        # Meta parameters share a null pointer, so shard first and skip that remapping.
        prepare_fsdp2 = accelerator._prepare_fsdp2

        def prepare(*args):
            if not any(obj is policy for obj in args):
                return prepare_fsdp2(*args)
            prepared = iter(prepare_fsdp2(*(obj for obj in args if obj is not policy)))
            if not any(model is policy for model in accelerator._models):
                accelerator._models.append(policy)
            return tuple(policy if obj is policy else next(prepared) for obj in args)

        accelerator._prepare_fsdp2 = prepare
        try:
            return super()._prepare_for_training(
                max_steps, train_dataloader, resume_from_checkpoint
            )
        finally:
            accelerator._prepare_fsdp2 = prepare_fsdp2


def main(args):
    logger = get_logger("DPO-Trainer")

    # Initialize the partial state for distributed training
    state, master_process = setup_distributed_state(logger)

    # Log what FSDP will do and refuse configurations whose export would be empty
    fsdp_enabled = is_fsdp_enabled(state)
    validate_fsdp_export(state, logger)

    version = fsdp_version(state)
    efficient_loading = fsdp_cpu_ram_efficient_loading(state)
    if efficient_loading and (version != 2 or not args.ref_model_name_or_path):
        raise RuntimeError(
            "DPO CPU RAM-efficient loading requires FSDP2 and an explicit --ref_model_name_or_path."
        )
    if version == 2 and args.precompute_ref_log_probs:
        raise RuntimeError(
            "TRL's reference log-prob precomputation does not support FSDP2 sharded weights. "
            "Omit --precompute_ref_log_probs to score the reference during training."
        )

    dataset = load_and_shuffle_dataset(args, state, logger)

    # Convert the dataset so that the prompt is explicitly defined.
    # Why? -> https://huggingface.co/docs/trl/main/en/dpo_trainer#expected-dataset-type
    if not has_column(dataset, "prompt"):
        if master_process:
            dataset = dataset.map(
                trl.extract_prompt,
                num_proc=args.num_proc,
                desc="Extracting prompt from the data",
                load_from_cache_file=False,
            )

        state.wait_for_everyone()
        if not master_process:
            dataset = dataset.map(
                trl.extract_prompt,
                num_proc=args.num_proc,
                desc="Extracting prompt from the data",
                load_from_cache_file=True,
            )

    # Split into train/test sets if requested
    dataset = split_dataset_from_args(dataset, args, master_process, state)

    if isinstance(dataset, DatasetDict):
        train_dataset, eval_dataset = dataset["train"], dataset.get("test")
    else:
        train_dataset, eval_dataset = dataset, None
    has_eval = eval_dataset is not None

    # Load the tokenizer and validate it
    tokenizer = load_tokenizer(
        args.model_name_or_path, args.max_length, args.cache_dir, args.chat_template_path
    )

    # Initialize the model and reference model explicitly
    dtype = torch.bfloat16 if args.bf16 else torch.float32
    model_kwargs = {
        "cache_dir": args.cache_dir,
        "attn_implementation": args.attn_implementation,
        "dtype": dtype,
        "trust_remote_code": True,
        "device_map": device_map_for(state),
        "use_cache": not args.gradient_checkpointing,
    }

    load_weights = not efficient_loading or master_process
    model = load_dpo_model(args.model_name_or_path, model_kwargs, load_weights=load_weights)

    # Load reference model if specified, otherwise set to None
    if args.ref_model_name_or_path is not None:
        ref_model = load_dpo_model(
            args.ref_model_name_or_path, model_kwargs, load_weights=load_weights
        )
        if efficient_loading:
            ref_model.requires_grad_(False)
    else:
        ref_model = None

    # Check if the `loss_type ` is valid.
    if isinstance(args.loss_type, str):
        assert args.loss_type in LOSS_DESCRIPTIONS, (
            f"Invalid loss type '{args.loss_type}'. Supported loss types are: {', '.join(LOSS_DESCRIPTIONS.keys())}."
        )
    elif isinstance(args.loss_type, list):
        for loss_type in args.loss_type:
            assert loss_type in LOSS_DESCRIPTIONS, (
                f"Invalid loss type '{loss_type}'. Supported loss types are: {', '.join(LOSS_DESCRIPTIONS.keys())}."
            )
    else:
        raise ValueError(
            f"Invalid loss type '{args.loss_type}'. Supported loss types are: {', '.join(LOSS_DESCRIPTIONS.keys())}."
        )

    # Get the job ID from the environment variable or set it to "local" if not available
    jobid = os.getenv("SLURM_JOB_ID", "local")

    # Set the `WANDB_PROJECT` to args.wandb_project
    os.environ["WANDB_PROJECT"] = args.wandb_project

    resolve_warmup(args, master_process, logger)

    # TRL >= 0.29 removed the prompt/completion split from `DPOConfig`, so the
    # prompt can no longer be capped separately: `--max_length` bounds the whole
    # sequence and `truncation_mode` decides which end survives.
    if args.truncation_mode == "keep_end" and master_process:
        logger.warning(
            "truncation_mode='keep_end' is deprecated by TRL (removal in TRL 2.0.0). "
            "It keeps the completion and drops the start of the prompt; the "
            "forward-compatible 'keep_start' does the opposite. Choose deliberately."
        )

    # See https://huggingface.co/docs/trl/main/en/dpo_trainer#trl.DPOConfig
    # See https://huggingface.co/docs/transformers/main_classes/trainer#transformers.TrainingArguments
    training_args = trl.DPOConfig(
        dataset_num_proc=args.num_proc,
        max_length=args.max_length,
        truncation_mode=args.truncation_mode,
        padding_free=args.padding_free,
        activation_offloading=args.activation_offloading,
        precompute_ref_log_probs=args.precompute_ref_log_probs,
        precompute_ref_batch_size=args.precompute_ref_batch_size
        if args.precompute_ref_batch_size
        else args.per_device_train_batch_size * 2,
        loss_type=args.loss_type,
        beta=args.beta,
        loss_weights=args.loss_weights,
        sync_ref_model=args.sync_ref_model if not args.precompute_ref_log_probs else False,
        ref_model_sync_steps=args.ref_model_sync_steps
        if not args.precompute_ref_log_probs
        else None,
        output_dir=args.checkpoint_dir,
        use_liger_kernel=args.use_liger_kernel,
        router_aux_loss_coef=args.router_aux_loss_coef,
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

    # Shard the reference per decoder layer and, for meta ranks, broadcast rank 0's weights
    # inside DPOTrainer.__init__ before the reference is used.
    trainer_class = RamEfficientDPOTrainer if efficient_loading else trl.DPOTrainer
    installed = install_trl_fsdp_auto_wrap(
        logger if master_process else None, sync_reference_weights=efficient_loading
    )
    if efficient_loading and not installed:
        raise RuntimeError(
            "Cannot install synchronized FSDP2 reference loading in this TRL version."
        )

    # See https://huggingface.co/docs/trl/main/en/dpo_trainer#trl.DPOTrainer
    trainer = trainer_class(
        model=model,
        ref_model=ref_model,
        processing_class=tokenizer,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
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
        "--ref_model_name_or_path",
        type=str,
        default=None,
        help="Optional reference model to use. If not provided, the trainer may initialize or use the model_name_or_path as reference.",
    )
    # Tokenization / truncation / padding
    parser.add_argument(
        "--max_length",
        type=int,
        default=4096,
        help="Maximum sequence length for tokenization / model.",
    )
    parser.add_argument(
        "--truncation_mode",
        type=str,
        choices=["keep_start", "keep_end"],
        default="keep_start",
        help=(
            "Which end of an over-long sequence survives truncation. TRL's only "
            "forward-compatible value is 'keep_start' (its default); 'keep_end' is "
            "deprecated by TRL and will be removed in TRL 2.0. NOTE the behaviour: with "
            "'keep_start' a long prompt can push the completion out of the window, "
            "whereas 'keep_end' keeps the completion and drops the prompt's beginning."
        ),
    )
    parser.add_argument(
        "--padding_free",
        action="store_true",
        help="If set, use padding-free training to reduce memory overhead.",
    )
    parser.add_argument(
        "--activation_offloading",
        action="store_true",
        help=(
            "If set, offload the autograd-saved activations of the policy to CPU and fetch "
            "them back during the backward (TRL's DPOConfig.activation_offloading, applied "
            "around training_step). Trades host<->device bandwidth for GPU memory: it does "
            "not shrink the forward's own peak, only what stays resident between the "
            "forward and the backward. Pairs well with --gradient_checkpointing."
        ),
    )
    # Reference precompute options
    parser.add_argument(
        "--precompute_ref_log_probs",
        action="store_true",
        help="Precompute reference log probabilities for efficiency.",
    )
    parser.add_argument(
        "--precompute_ref_batch_size",
        type=int,
        default=None,
        help="Batch size for precomputing reference log probabilities. If not set, defaults are used.",
    )
    # Loss configuration
    parser.add_argument(
        "--loss_type",
        type=str,
        nargs="+",
        default=["apo_zero"],
        help="Loss type(s) to use. Can pass multiple values. See LOSS_DESCRIPTIONS in the script.",
    )
    parser.add_argument(
        "--loss_weights",
        type=float,
        nargs="+",
        default=None,
        help="Optional weights for each loss when providing multiple loss types.",
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=0.1,
        help="Beta parameter controlling deviation from reference model for certain losses.",
    )
    # Reference model syncing
    parser.add_argument(
        "--sync_ref_model",
        action="store_true",
        help="Whether to synchronize the reference model with the active model periodically. If `precompute_ref_log_probs` is set, this will be set to False automatically.",
    )
    parser.add_argument(
        "--ref_model_sync_steps",
        type=int,
        default=100,
        help="Number of steps between synchronizing the reference model (if sync_ref_model is set).",
    )
    # Experimental / other
    parser.add_argument(
        "--use_liger_kernel",
        action="store_true",
        help="Use the Liger kernel for training (experimental).",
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
            "Freeze the MoE router/gate parameters of the policy (no effect on dense models). "
            "Preserves the pretrained routing function but not the routing behaviour, since the "
            "router's input keeps training. The reference model's routers are never trained."
        ),
    )

    args = parser.parse_args()

    main(args)
