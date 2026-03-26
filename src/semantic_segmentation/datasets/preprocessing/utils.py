from vidata.file_manager import FileManager
from vidata.io import load_image, save_image


def reduce_class_id(file_in: str, file_out: str, delta=1) -> None:
    """Process a single file.

    Args:
        file (str): path to file
    """
    mask, _ = load_image(file_in)
    mask -= delta
    save_image(mask, file_out)


def get_file_names(input_dir, file_type, pattern, output_dir, expected_len, output_type=None):
    output_dir.mkdir(parents=True, exist_ok=True)

    file_manager = FileManager(input_dir, file_type, pattern)
    assert (
        len(file_manager) == expected_len
    )  # CHECK YOUR PATHS, there is a mismatch to the expected number of files

    files_out = [output_dir / f.name for f in file_manager]
    if output_type is not None:
        print(file_type, output_type)
        files_out = [str(file).replace(file_type, output_type) for file in files_out]

    return file_manager.files, files_out
