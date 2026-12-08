"""Shared utilities used across llm-foundry modules.

Modules:
    - dataset_loader: DatasetLoader
    - logging: get_logger
    - save_dataset: save_dataset
    - files: list_matching_files, infer_file_features
    - metadata: read_metadata, write_metadata, save_metadata, initialize_or_load_metadata
    - io: append_jsonl, iter_jsonl
    - triton_cache: setup_triton_cache
    - prebuilt: is_prebuilt_dataset, resolve_prebuilt_dataset, load_dataset_from_disk,
      save_dataset_to_disk
    - router_aux_loss: efficient_load_balancing_loss, moe_configs
"""
