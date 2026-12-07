"""Read only the characters list from a standard zip-format torch.save checkpoint.

Does not import torch, unpickle the checkpoint, or execute checkpoint contents.
Run from project root: .\\.venv\\Scripts\\python.exe .\\src\\check_crnn_alphabet_no_torch.py
"""

from __future__ import annotations

import argparse
import pickletools
import zipfile
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", nargs="?", type=Path,
                        default=Path("models/ukrainian_crnn.pth"))
    args = parser.parse_args()
    with zipfile.ZipFile(args.checkpoint) as archive:
        paths = [name for name in archive.namelist() if name.endswith("/data.pkl")]
        if len(paths) != 1:
            raise SystemExit("Не знайдено однозначного data.pkl: потрібен звичайний zip checkpoint PyTorch.")
        operations = list(pickletools.genops(archive.read(paths[0])))

    indexes = [index for index, (op, arg, _) in enumerate(operations)
               if op.name in {"SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8"}
               and arg == "characters"]
    if len(indexes) != 1:
        raise SystemExit("Ключ characters відсутній або неоднозначний. Не вгадую алфавіт.")
    alphabet = []
    for op, arg, _ in operations[indexes[0] + 1:]:
        if op.name in {"SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8"}:
            alphabet.append(arg)
        elif op.name == "APPENDS":
            break
        elif op.name not in {"EMPTY_LIST", "MEMOIZE", "BINPUT", "LONG_BINPUT", "MARK"}:
            raise SystemExit(f"Неочікуваний формат списку characters ({op.name}).")
    else:
        raise SystemExit("Список characters не завершений: APPENDS не знайдено.")
    if not alphabet or any(len(char) != 1 for char in alphabet) or len(alphabet) != len(set(alphabet)):
        raise SystemExit("Прочитаний алфавіт виглядає некоректним.")

    required = "0123456789+-=×÷·⋅/()йїєґ"
    print("Класів:", len(alphabet))
    print("Відсутні зі списку цифр, знаків і літер:", sorted(set(required) - set(alphabet)))
    print("Знайдені цифри:", sorted(set("0123456789") & set(alphabet)))


if __name__ == "__main__":
    main()
