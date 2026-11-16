import os
from pathlib import Path

SCRIPT_DIR = Path(__file__).parent.resolve()
SCRIPT_FILE = Path(__file__).resolve()
REPORT_FILE = SCRIPT_DIR / "report.txt"

# Файлы, которые не нужно читать (сам скрипт и отчёт)
SKIP_FILES = {SCRIPT_FILE, REPORT_FILE, SCRIPT_DIR / "pnpm-lock.yaml", SCRIPT_DIR / "package.json", SCRIPT_DIR / "pnpm-workspace.yaml", SCRIPT_DIR / "package-lock.json"}

# Папки, которые стоит пропускать
SKIP_DIRS = {'.git', '__pycache__', 'node_modules', '.venv', 'venv',
             '.idea', '.vscode', 'dist', 'build', '.omo', '.codegraph', 'mfa_dict'}


def read_files(directory: Path):
    """Рекурсивно читает все текстовые файлы и возвращает список блоков."""
    blocks = []

    for root, dirs, files in os.walk(directory):
        # Пропускаем служебные папки
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)

        for name in sorted(files):
            path = (Path(root) / name).resolve()
            if path in SKIP_FILES:
                continue

            try:
                text = path.read_text(encoding='utf-8')
            except (UnicodeDecodeError, PermissionError, OSError):
                # Бинарные/недоступные файлы пропускаем
                continue

            rel = path.relative_to(directory)
            blocks.append(f"=== {rel} ===\n{text}\n")

    return blocks


def main():
    blocks = read_files(SCRIPT_DIR)
    REPORT_FILE.write_text("\n".join(blocks), encoding='utf-8')
    print(f"Обработано файлов: {len(blocks)}")
    print(f"Результат: {REPORT_FILE}")


if __name__ == "__main__":
    main()