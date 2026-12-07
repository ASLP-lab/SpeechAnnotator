from pathlib import Path

res_dir = Path(__file__).parent / "res"


def change_res(path):
    global res_dir
    res_dir = Path(path)


def find_res(rel):
    return (res_dir / rel).as_posix()
