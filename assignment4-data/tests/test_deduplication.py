import logging

from xopen import xopen

from .adapters import run_exact_line_deduplication, run_minhash_deduplication
from .common import FIXTURES_PATH

logger = logging.getLogger(__name__)


def test_exact_line_deduplication(tmp_path):
    documents_with_line_duplicates_paths = list(
        (FIXTURES_PATH / "documents_with_line_duplicates").glob("doc*.txt")
    )
    documents_without_line_duplicates_paths = list(
        (FIXTURES_PATH / "documents_line_deduplicated").glob("doc*.txt")
    )
    # 加载去重后的文档
    deduplicated_documents = []
    for path in documents_without_line_duplicates_paths:
        with open(path) as f:
            deduplicated_documents.append(f.read())

    run_exact_line_deduplication(
        input_files=documents_with_line_duplicates_paths, output_directory=tmp_path
    )
    output_filepaths = list(tmp_path.glob("*"))

    assert len(output_filepaths) == 5
    for filepath in output_filepaths:
        with xopen(filepath) as f:
            output_file_contents = f.read()
            try:
                deduplicated_documents.remove(output_file_contents)
            except ValueError:
                raise ValueError(
                    f"Failed to find output file {filepath} contents {output_file_contents.__repr__()} in "
                    f"expected deduplicated documents {deduplicated_documents}."
                )
    assert len(deduplicated_documents) == 0


def test_minhash_deduplication_exact_duplicates(tmp_path):
    """
    验证 MinHash 去重能正确识别并删除完全重复的文档。
    """
    documents_with_line_duplicates_paths = list(
        (FIXTURES_PATH / "documents_with_line_duplicates").glob("doc*.txt")
    )
    # 加载去重后的文档
    deduplicated_documents = []
    for path in documents_with_line_duplicates_paths:
        # 注意：文档 1 和文档 2 完全重复，因此
        # 只保留其中一份。
        if path.name == "doc2.txt":
            continue
        with open(path) as f:
            deduplicated_documents.append(f.read())

    run_minhash_deduplication(
        input_files=documents_with_line_duplicates_paths,
        output_directory=tmp_path,
        num_hashes=100,
        num_bands=10,
        ngrams=5,
        jaccard_threshold=0.8,
    )
    output_filepaths = list(tmp_path.glob("*"))
    assert len(output_filepaths) == 4
    for filepath in output_filepaths:
        with xopen(filepath) as f:
            output_file_contents = f.read()
            try:
                deduplicated_documents.remove(output_file_contents)
            except ValueError:
                raise ValueError(
                    f"Failed to find output file {filepath} contents {output_file_contents.__repr__()} in "
                    f"expected deduplicated documents {deduplicated_documents}."
                )
    assert len(deduplicated_documents) == 0


def test_minhash_deduplication_fuzzy_duplicates(tmp_path):
    """
    验证 MinHash 去重能正确识别并删除近似重复的文档。此处有两份 MIT 许可证文本，
    只有空白字符和署名略有不同。
    """
    documents_with_fuzzy_duplicates_paths = list(
        (FIXTURES_PATH / "documents_with_fuzzy_duplicates").glob("*.txt")
    )
    # 加载去重后的文档
    deduplicated_documents = []
    kept_duplicated_documents = []
    for path in documents_with_fuzzy_duplicates_paths:
        # rails_mit_license.txt 与 react_mit_license.txt 近似重复，
        # 因此只保留其中一份。
        with open(path) as f:
            if (
                path.name == "rails_mit_license.txt"
                or path.name == "react_mit_license.txt"
            ):
                kept_duplicated_documents.append(f.read())
            else:
                deduplicated_documents.append(f.read())

    run_minhash_deduplication(
        input_files=documents_with_fuzzy_duplicates_paths,
        output_directory=tmp_path,
        num_hashes=500,
        num_bands=50,
        ngrams=5,
        jaccard_threshold=0.8,
    )
    output_filepaths = list(tmp_path.glob("*"))
    assert len(output_filepaths) == 2
    for filepath in output_filepaths:
        with xopen(filepath) as f:
            output_file_contents = f.read()
            if output_file_contents in deduplicated_documents:
                deduplicated_documents.remove(output_file_contents)
            elif output_file_contents in kept_duplicated_documents:
                kept_duplicated_documents.remove(output_file_contents)
            else:
                raise ValueError(
                    f"Failed to find output file {filepath} contents {output_file_contents.__repr__()} in "
                    f"expected deduplicated documents {deduplicated_documents} or "
                    f"kept duplicated documents {kept_duplicated_documents}."
                )
    assert len(deduplicated_documents) == 0
    # 对于这两个参与去重的文档，应保留其中一份并删除另一份。
    assert len(kept_duplicated_documents) == 1
