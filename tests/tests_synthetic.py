"""
Synthetic generation test suite.

Run with:
    pytest tests/tests_synthetic.py

Requirements:
- torch
- transformers
- datasets
"""

import argparse
import importlib
import json
import os
import runpy
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.pycache_prefix = os.path.join(tempfile.gettempdir(), "pycache")
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
SYNTHETIC_DIR = os.path.join(REPO_ROOT, "synthetic")
if SYNTHETIC_DIR not in sys.path:
    sys.path.insert(0, SYNTHETIC_DIR)

# Patch heavyweight optional imports so utility tests can run on CPU-only machines.
sys.modules.setdefault("vllm", MagicMock())
sys.modules.setdefault("datatrove", MagicMock())
sys.modules.setdefault("datatrove.utils", MagicMock())
sys.modules.setdefault("datatrove.utils.logging", MagicMock(logger=MagicMock()))

from utils import (  # noqa: E402
    DatasetLoader,
    build_sampling_params,
    chunk_text,
    constitutional_generation,
    critique_response,
    detect_failure_reason,
    get_nvidia_smi_vram,
    iter_jsonl,
    prepare_output_file,
    revise_response,
    run_cai_rollouts,
    run_rollouts,
    save_cai_sample,
    save_samples,
    setup_triton_cache,
)


def _write_jsonl(path: str | Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def _read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def _mock_word_tokenizer():
    tokenizer = MagicMock()

    def tokenize(text, **kwargs):
        result = MagicMock()
        result.input_ids = list(range(len(text.split())))
        return result

    tokenizer.side_effect = tokenize
    tokenizer.__call__ = tokenize
    tokenizer.decode = lambda ids, **kwargs: " ".join(f"w{i}" for i in ids)
    return tokenizer


def _mock_chat_tokenizer():
    """
    Fake tokenizer that turns chat messages into readable text.
    """
    tokenizer = MagicMock()
    tokenizer.apply_chat_template = lambda messages, **kwargs: "\n".join(
        f"<|{message['role']}|>{message['content']}" for message in messages
    )
    return tokenizer


def _mock_capturing_model(text: str = "Generated text"):
    """
    Fake model that writes down the prompt instead of generating text.
    """
    model = MagicMock()
    model.captured_prompts = []

    def generate(prompts, *args, **kwargs):
        model.captured_prompts.append(list(prompts))
        output = MagicMock()
        output.outputs = [MagicMock(text=text)]
        return [output for _ in prompts]

    model.generate.side_effect = generate
    return model


def test_detect_failure_reason_handles_known_failures_and_empty_inputs():
    with tempfile.TemporaryDirectory() as tmpdir:
        cases = {
            "oom.log": ("torch.OutOfMemoryError: CUDA out of memory\n", "OOM"),
            "timeout.log": ("Running...\nCANCELLED DUE TO TIME LIMIT\n", "timeout"),
            "server.log": ("Failed to start VLLMServer server\n", "server_fail"),
            "clean.log": ("Generation complete\n", None),
            "empty.log": ("", None),
        }
        for filename, (content, expected) in cases.items():
            path = Path(tmpdir) / filename
            path.write_text(content)
            assert detect_failure_reason(path) == expected

        large_log = Path(tmpdir) / "large.log"
        large_log.write_text("x" * 200_000 + "\nOutOfMemoryError\n")
        assert detect_failure_reason(large_log) == "OOM"
        assert detect_failure_reason(Path(tmpdir) / "missing.log") is None
        assert detect_failure_reason(None) is None


def test_build_sampling_params_forwards_generation_options_and_eos():
    args = argparse.Namespace(
        max_length=128,
        num_return_sequences=3,
        temperature=0.7,
        repetition_penalty=1.2,
        top_k=11,
        top_p=0.9,
    )
    tokenizer = MagicMock(eos_token="<eos>", eos_token_id=42)
    with patch("utils.SamplingParams") as sampling_params:
        assert build_sampling_params(args, tokenizer) is sampling_params.return_value
    sampling_params.assert_called_once_with(
        max_tokens=128,
        stop=["<eos>"],
        stop_token_ids=[42],
        n=3,
        temperature=0.7,
        repetition_penalty=1.2,
        top_k=11,
        top_p=0.9,
    )


def test_prepare_output_file_creates_and_resumes_without_truncating(tmp_path):
    output_dir = tmp_path / "nested" / "output"
    output_path = output_dir / "samples.jsonl"
    args = argparse.Namespace(
        output_dir=str(output_dir), output_file=output_path.name, row_start=None
    )

    assert prepare_output_file(args) == (str(output_path), 0)
    assert output_path.read_bytes() == b""

    progress = '{"row": 3}\nnot json\n{"row": "8"}\n{"row": 5}\n{"row": "bad"}\n{}\n'
    output_path.write_text(progress, encoding="utf-8")
    assert prepare_output_file(args) == (str(output_path), 9)
    args.row_start = 0
    assert prepare_output_file(args) == (str(output_path), 0)
    assert output_path.read_text(encoding="utf-8") == progress


def test_generation_entry_points_resume_with_their_own_rollout_options(tmp_path):
    dataset_path = tmp_path / "source.jsonl"
    rows = [{"text": "Already processed"}, {"text": "Next prompt"}]
    _write_jsonl(dataset_path, rows)
    constitution_path = tmp_path / "constitution.md"
    constitution_path.write_text("Be concise.", encoding="utf-8")

    for script_name, rollout_name, local_args, expected in (
        (
            "generate",
            "run_rollouts",
            ["--text_column", "text", "--system", "Summarize.", "--chunk_once"],
            {"text_column": "text", "system": "Summarize.", "chunk_once": True},
        ),
        (
            "generate_cai",
            "run_cai_rollouts",
            [
                "--prompt_column",
                "text",
                "--constitution_file",
                str(constitution_path),
                "--enable_critique",
            ],
            {"prompt_column": "text", "system": "Be concise.", "enable_critique": True},
        ),
    ):
        script_path = os.path.join(SYNTHETIC_DIR, f"{script_name}.py")
        output_dir = tmp_path / script_name
        output_dir.mkdir()
        output_path = output_dir / "output.jsonl"
        _write_jsonl(output_path, [{"row": 0}])
        argv = [
            script_path,
            "--model_name_or_path",
            "mock-model",
            "--dataset_path",
            str(dataset_path),
            "--output_dir",
            str(output_dir),
            "--cache_dir",
            str(tmp_path / "cache"),
            "--enable_thinking",
            *local_args,
        ]
        with (
            patch.object(sys, "argv", argv),
            patch("utils.setup_triton_cache"),
            patch("utils.load_model_and_tokenizer", return_value=(MagicMock(), MagicMock())),
            patch(f"utils.{rollout_name}") as rollout,
        ):
            runpy.run_path(script_path, run_name="__main__")

        rollout.assert_called_once()
        assert rollout.call_args.args == (rows[1], 1)
        assert rollout.call_args.kwargs["file_path"] == str(output_path)
        assert rollout.call_args.kwargs["enable_thinking"] is True
        assert {name: rollout.call_args.kwargs[name] for name in expected} == expected
        assert _read_jsonl(output_path) == [{"row": 0}]


def test_iter_jsonl_skips_blank_malformed_and_non_object_lines():
    with tempfile.TemporaryDirectory() as tmpdir:
        assert list(iter_jsonl(os.path.join(tmpdir, "missing.jsonl"))) == []

        path = os.path.join(tmpdir, "mixed.jsonl")
        Path(path).write_text('{"a": 1}\n\n{bad\n[1, 2]\n3\n{"b": 2}\n', encoding="utf-8")
        assert list(iter_jsonl(path)) == [{"a": 1}, {"b": 2}]


def test_save_samples_appends_utf8_jsonl_with_chunk_and_metadata():
    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = os.path.join(tmpdir, "output.jsonl")

        save_samples(output_path, row=0, seed_text="Olá", rollouts=["One"], metadata={})
        save_samples(
            output_path,
            row=1,
            seed_text="Chunked",
            rollouts=["Two", "Three"],
            metadata={"source": "test"},
            chunk=3,
        )

        records = _read_jsonl(output_path)
        assert records == [
            {"row": 0, "seed_text": "Olá", "rollouts": ["One"], "chunk": None, "metadata": {}},
            {
                "row": 1,
                "seed_text": "Chunked",
                "rollouts": ["Two", "Three"],
                "chunk": 3,
                "metadata": {"source": "test"},
            },
        ]
        assert "Olá" in Path(output_path).read_text(encoding="utf-8")


def test_save_cai_sample_preserves_nested_results_metadata_and_unicode():
    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = os.path.join(tmpdir, "cai_output.jsonl")
        result = {
            "initial_responses": ["Ola"],
            "final_responses": ["Olá, tudo ótimo!"],
            "critiques": [["Add accents"]],
            "revisions": [["Olá, tudo ótimo!"]],
        }

        save_cai_sample(
            output_path,
            row=4,
            instruction="Cumprimente.",
            cai_result=result,
            metadata={"lang": "pt"},
        )

        record = _read_jsonl(output_path)[0]
        assert record == {
            "row": 4,
            "instruction": "Cumprimente.",
            "initial_responses": ["Ola"],
            "final_responses": ["Olá, tudo ótimo!"],
            "critiques": [["Add accents"]],
            "revisions": [["Olá, tudo ótimo!"]],
            "metadata": {"lang": "pt"},
        }


def test_chunk_text_splits_on_token_boundaries_and_can_keep_first_chunk_only():
    tokenizer = _mock_word_tokenizer()

    assert chunk_text("one two three", tokenizer, max_chunk_size=10, chunk_once=False) == [
        "w0 w1 w2"
    ]
    assert chunk_text(" ".join(f"word{i}" for i in range(11)), tokenizer, 10, False) == [
        "w0 w1 w2 w3 w4 w5 w6 w7 w8 w9",
        "w10",
    ]
    assert chunk_text(" ".join(f"word{i}" for i in range(20)), tokenizer, 5, True) == [
        "w0 w1 w2 w3 w4"
    ]


def test_setup_triton_cache_sets_rank_directory_and_removes_stale_files():
    original_env = {
        key: os.environ.get(key)
        for key in ["TRITON_CACHE_DIR", "SLURM_JOB_ID", "LOCAL_RANK", "CUDA_VISIBLE_DEVICES"]
    }
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_root = os.path.join(tmpdir, "triton")
            os.environ["TRITON_CACHE_DIR"] = cache_root
            os.environ["SLURM_JOB_ID"] = "99"
            # LOCAL_RANK takes priority over CUDA_VISIBLE_DEVICES when both are set.
            os.environ["LOCAL_RANK"] = "2"
            os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"

            # The rank should come from LOCAL_RANK, not CUDA_VISIBLE_DEVICES.
            rank_dir = os.path.join(cache_root, "rank_2")
            os.makedirs(rank_dir, exist_ok=True)
            stale_file = os.path.join(rank_dir, "stale_kernel.so")
            fresh_file = os.path.join(rank_dir, "fresh_kernel.so")
            Path(stale_file).write_text("old data")
            Path(fresh_file).write_text("new data")
            old_time = time.time() - 7200
            os.utime(stale_file, (old_time, old_time))

            setup_triton_cache()

            assert os.environ["TRITON_CACHE_DIR"] == rank_dir
            assert os.path.isdir(rank_dir)
            assert not os.path.exists(stale_file)
            assert os.path.exists(fresh_file)
    finally:
        for key, value in original_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def test_dataset_loader_reads_local_jsonl_files_and_directories():
    with tempfile.TemporaryDirectory() as tmpdir:
        file_path = os.path.join(tmpdir, "data.jsonl")
        _write_jsonl(file_path, [{"text": f"Sample {index}", "label": index} for index in range(3)])

        file_dataset = DatasetLoader(path=file_path, cache_dir=tmpdir).load()
        assert len(file_dataset) == 3
        assert file_dataset[0]["text"] == "Sample 0"
        assert "label" in file_dataset.column_names

        data_dir = os.path.join(tmpdir, "dataset_dir")
        os.makedirs(data_dir)
        for shard in range(2):
            _write_jsonl(
                os.path.join(data_dir, f"shard_{shard}.jsonl"),
                [{"text": f"s{shard}_{i}"} for i in range(2)],
            )

        directory_dataset = DatasetLoader(path=data_dir, cache_dir=tmpdir).load()
        assert len(directory_dataset) == 4


def test_dataset_loader_shuffle_is_seeded_and_optional():
    with tempfile.TemporaryDirectory() as tmpdir:
        file_path = os.path.join(tmpdir, "shuffle_data.jsonl")
        _write_jsonl(file_path, [{"text": f"Item {index}", "idx": index} for index in range(20)])

        seeded_a = DatasetLoader(path=file_path, seed=42, cache_dir=tmpdir).load()
        seeded_b = DatasetLoader(path=file_path, seed=42, cache_dir=tmpdir).load()
        different_seed = DatasetLoader(path=file_path, seed=123, cache_dir=tmpdir).load()
        unshuffled = DatasetLoader(path=file_path, cache_dir=tmpdir).load()

        assert list(seeded_a["idx"]) == list(seeded_b["idx"])
        assert list(seeded_a["idx"]) != list(different_seed["idx"])
        assert list(unshuffled["idx"]) == list(range(20))


def test_dataset_loader_rejects_unsupported_files_and_empty_directories():
    with tempfile.TemporaryDirectory() as tmpdir:
        bad_path = os.path.join(tmpdir, "data.xml")
        Path(bad_path).write_text("<a/>")

        try:
            DatasetLoader(path=bad_path, cache_dir=tmpdir).load()
            raise AssertionError("Unsupported file format should raise ValueError")
        except ValueError as error:
            assert "Unsupported file format" in str(error)

        empty_dir = os.path.join(tmpdir, "empty_dir")
        os.makedirs(empty_dir)
        try:
            DatasetLoader(path=empty_dir, cache_dir=tmpdir).load()
            raise AssertionError("Empty directory should raise ValueError")
        except ValueError as error:
            assert "No .jsonl or .parquet" in str(error)


def test_dataset_loader_reads_txt_and_csv_and_honours_file_type():
    with tempfile.TemporaryDirectory() as tmpdir:
        txt_dir = os.path.join(tmpdir, "txt_dir")
        os.makedirs(txt_dir)
        Path(txt_dir, "a.txt").write_text("hello\nworld\n")
        csv_path = os.path.join(tmpdir, "data.csv")
        Path(csv_path).write_text("a,b\n1,2\n")

        assert DatasetLoader(path=csv_path, cache_dir=tmpdir).load_rows() == [{"a": 1, "b": 2}]
        assert len(DatasetLoader(path=txt_dir, cache_dir=tmpdir, file_type="txt").load()) == 2

        try:
            DatasetLoader(path=txt_dir, cache_dir=tmpdir).load()
            raise AssertionError("txt files are not auto-detected in directories")
        except ValueError as error:
            assert "No .jsonl or .parquet" in str(error)


def test_dataset_loader_reads_parquet_when_pyarrow_is_available():
    try:
        pa = importlib.import_module("pyarrow")
        pq = importlib.import_module("pyarrow.parquet")
    except ImportError:
        return

    with tempfile.TemporaryDirectory() as tmpdir:
        parquet_path = os.path.join(tmpdir, "data.parquet")
        table = pa.table({"text": [f"row_{index}" for index in range(8)], "id": list(range(8))})
        pq.write_table(table, parquet_path)

        dataset = DatasetLoader(path=parquet_path, cache_dir=tmpdir).load()
        assert len(dataset) == 8
        assert "text" in dataset.column_names


def test_get_nvidia_smi_vram_parses_output_and_falls_back_on_errors():
    with patch("subprocess.check_output", side_effect=FileNotFoundError("nvidia-smi not found")):
        assert get_nvidia_smi_vram() == [0.0]

    with patch("subprocess.check_output", return_value=b"4096\n8192\n"):
        assert get_nvidia_smi_vram() == [4.0, 8.0]


def test_constitutional_generation_returns_initial_responses_when_critique_is_disabled():
    with patch("utils.generate_rollouts", return_value=["Response A", "Response B"]):
        result = constitutional_generation(
            model=MagicMock(),
            tokenizer=MagicMock(),
            user_prompt="Test prompt",
            system="Be helpful.",
            sampling_params=MagicMock(),
            enable_critique=False,
        )

    assert result == {
        "initial_responses": ["Response A", "Response B"],
        "final_responses": ["Response A", "Response B"],
        "critiques": [],
        "revisions": [],
    }


def test_constitutional_generation_runs_requested_critique_revision_iterations():
    with (
        patch("utils.generate_rollouts", return_value=["Initial resp"]),
        patch("utils.critique_response", return_value=["Critique text"]) as critique_mock,
        patch("utils.revise_response", return_value=["Revised resp"]) as revise_mock,
    ):
        result = constitutional_generation(
            model=MagicMock(),
            tokenizer=MagicMock(),
            user_prompt="Write a poem",
            system="Be creative.",
            sampling_params=MagicMock(),
            enable_critique=True,
            max_revisions=2,
        )

    assert result["initial_responses"] == ["Initial resp"]
    assert result["final_responses"] == ["Revised resp"]
    assert result["critiques"] == [["Critique text"], ["Critique text"]]
    assert result["revisions"] == [["Revised resp"], ["Revised resp"]]
    assert critique_mock.call_count == 2
    assert revise_mock.call_count == 2


# Stand-in for a model answer produced in thinking mode: reasoning first, then the answer.
RESPONSE_WITH_THINKING = (
    "<think>\nLet me reason about Paris.\n</think>\nParis is the capital of France."
)


def test_critique_response_keeps_answers_and_strips_previous_thinking():
    tokenizer = _mock_chat_tokenizer()
    model = _mock_capturing_model()
    plain_answer = "The capital is Paris."

    critique_response(
        model=model,
        tokenizer=tokenizer,
        user_prompt="What is the capital of France?",
        responses=[RESPONSE_WITH_THINKING, plain_answer],
        system="Be helpful.",
        sampling_params=MagicMock(),
        enable_thinking=True,
    )

    thinking_prompt, plain_prompt = model.captured_prompts[0]
    assert "<think>" not in thinking_prompt
    assert "</think>" not in thinking_prompt
    assert "Paris is the capital of France." in thinking_prompt
    assert plain_answer in plain_prompt


def test_revise_response_excludes_previous_thinking_blocks():
    """The revision prompt must not carry over thinking blocks from the draft or the critique.

    Both of those are model output from the previous round, so both can contain a
    thinking block.
    """
    tokenizer = _mock_chat_tokenizer()
    model = _mock_capturing_model()

    revise_response(
        model=model,
        tokenizer=tokenizer,
        user_prompt="What is the capital of France?",
        original_responses=[RESPONSE_WITH_THINKING],
        critiques=["<think>\nWeighing concision.\n</think>\nBe more concise."],
        system="Be helpful.",
        sampling_params=MagicMock(),
        enable_thinking=True,
    )

    user_turn = model.captured_prompts[0][0].split("<|user|>", 1)[1]

    assert "<think>" not in user_turn
    assert "</think>" not in user_turn
    assert "Paris is the capital of France." in user_turn
    assert "Be more concise." in user_turn


def test_run_rollouts_generates_for_each_chunk_and_saves_metadata():
    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = os.path.join(tmpdir, "rollouts.jsonl")
        tokenizer = _mock_word_tokenizer()

        with patch("utils.generate_rollouts", return_value=["Generated output"]) as generate_mock:
            run_rollouts(
                sample={
                    "text": "one two three four five six",
                    "source": "test_suite",
                    "ignored": True,
                },
                counter=7,
                text_column="text",
                metadata_columns=["source", "missing"],
                model=MagicMock(),
                tokenizer=tokenizer,
                sampling_params=MagicMock(),
                file_path=output_path,
                system="Summarize.",
                prompt_prefix="PREFIX: ",
                prompt_suffix=" :SUFFIX",
                max_chunk_size=3,
                chunk_once=False,
            )

        records = _read_jsonl(output_path)
        assert len(records) == 2
        assert [record["chunk"] for record in records] == [0, 1]
        assert all(record["row"] == 7 for record in records)
        assert all(record["metadata"] == {"source": "test_suite"} for record in records)
        assert generate_mock.call_args_list[0].kwargs["input_string"] == "PREFIX: w0 w1 w2 :SUFFIX"
        assert generate_mock.call_args_list[1].kwargs["input_string"] == "PREFIX: w3 w4 w5 :SUFFIX"


def test_run_cai_rollouts_saves_result_and_skips_oversized_prompts():
    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = os.path.join(tmpdir, "cai_rollouts.jsonl")
        tokenizer = MagicMock(return_value=MagicMock(input_ids=[0] * 10))
        cai_result = {
            "initial_responses": ["Gravity is..."],
            "final_responses": ["Gravity is a force..."],
            "critiques": [["Could be clearer"]],
            "revisions": [["Gravity is a force..."]],
        }

        with patch("utils.constitutional_generation", return_value=cai_result) as generation_mock:
            run_cai_rollouts(
                sample={"instruction": "Explain gravity", "topic": "physics"},
                counter=5,
                prompt_column="instruction",
                metadata_columns=["topic", "missing"],
                model=MagicMock(),
                tokenizer=tokenizer,
                sampling_params=MagicMock(),
                file_path=output_path,
                system="Be helpful.",
                prompt_prefix="Q: ",
                prompt_suffix="?",
                max_chunk_size=8192,
                enable_critique=True,
                max_revisions=1,
            )

        record = _read_jsonl(output_path)[0]
        assert record["row"] == 5
        assert record["instruction"] == "Explain gravity"
        assert record["final_responses"] == ["Gravity is a force..."]
        assert record["metadata"] == {"topic": "physics"}
        assert generation_mock.call_args.kwargs["user_prompt"] == "Q: Explain gravity?"

        tokenizer.return_value = MagicMock(input_ids=[0] * 10_000)
        with patch("utils.constitutional_generation") as oversized_generation_mock:
            run_cai_rollouts(
                sample={"instruction": "Very long prompt"},
                counter=6,
                prompt_column="instruction",
                metadata_columns=[],
                model=MagicMock(),
                tokenizer=tokenizer,
                sampling_params=MagicMock(),
                file_path=output_path,
                system="Be helpful.",
                prompt_prefix="",
                prompt_suffix="",
                max_chunk_size=100,
            )

        oversized_generation_mock.assert_not_called()
        assert len(_read_jsonl(output_path)) == 1
